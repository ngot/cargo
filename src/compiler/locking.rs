//! This module handles the locking logic during compilation.

use crate::util::flock;
use crate::{
    CargoResult,
    compiler::{BuildRunner, Unit},
    util::{FileLock, Filesystem},
};

use anyhow::bail;
use cargo_util::collections::HashMap;
use std::{
    fmt::{Display, Formatter},
    fs::File,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    sync::{Mutex, RwLock},
};
use tracing::instrument;

const IN_USE_LOCK: &str = ".cargo-in-use.lock";

/// Whether `file` is still the file at `path`, not one removed or replaced.
fn is_at(file: &File, path: &Path) -> CargoResult<bool> {
    match same_file::Handle::from_path(path) {
        Ok(at_path) => Ok(at_path == same_file::Handle::from_file(file.try_clone()?)?),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

/// A struct to store the lock handles for build units during compilation.
pub struct LockManager {
    locks: RwLock<HashMap<LockKey, FileLock>>,
    /// A second shared lock per unit, never released while this Cargo runs.
    /// The unit lock is released while a dirty unit waits for its job, and
    /// another Cargo's `build.gc` removes no directory with a lock it cannot
    /// take.
    claims: Mutex<Vec<FileLock>>,
    /// Whether a job may block on a unit's exclusive lock; see [`Contended`].
    may_block: AtomicBool,
}

/// A unit this build must rebuild whose exclusive lock another Cargo holds.
///
/// A Cargo keeps a shared lock on every unit it uses until its build ends. Two Cargos that each
/// blocked on the exclusive lock of a unit the other uses would wait forever, so a build that
/// cannot take one stops, lets go of all its locks, and builds again as the writer: it takes the
/// writer lock while holding no other, so only one Cargo at a time may block on a unit, and every
/// lock it waits for is released by a Cargo that never blocks on it in turn.
#[derive(Debug)]
pub struct Contended;

impl Display for Contended {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "another Cargo uses a unit this build must rebuild")
    }
}

impl std::error::Error for Contended {}

impl LockManager {
    pub fn new() -> Self {
        Self {
            locks: RwLock::new(HashMap::default()),
            claims: Mutex::new(Vec::new()),
            may_block: AtomicBool::new(false),
        }
    }

    /// Lets jobs block on a unit's exclusive lock; only for the build that holds the writer lock.
    pub fn allow_blocking(&self) {
        self.may_block.store(true, Ordering::Relaxed);
    }

    pub fn may_block(&self) -> bool {
        self.may_block.load(Ordering::Relaxed)
    }

    /// Takes a shared lock on a given [`Unit`]
    /// This prevents other Cargo instances from compiling (writing) to
    /// this build unit.
    ///
    /// This function returns a [`LockKey`] which can be used to
    /// upgrade/unlock the lock.
    #[instrument(skip_all, fields(key))]
    pub fn lock_shared(
        &self,
        build_runner: &BuildRunner<'_, '_>,
        unit: &Unit,
    ) -> CargoResult<LockKey> {
        let key = LockKey::from_unit(build_runner, unit);
        tracing::Span::current().record("key", key.0.to_str());

        let mut locks = self.locks.write().unwrap();
        if let Some(lock) = locks.get_mut(&key) {
            flock::lock_shared(lock.file())?;
        } else {
            let lock_msg = format!(
                "{} ({})",
                unit.pkg.name(),
                build_runner.files().unit_hash(unit)
            );
            let open = |path: &Path| {
                Filesystem::new(path.to_path_buf()).open_ro_shared_create(
                    path,
                    build_runner.bcx.gctx,
                    &lock_msg,
                )
            };
            let claim_path = key.0.with_file_name(IN_USE_LOCK);
            // `build.gc` may remove the unit while this waits for its lock: the
            // lock is then on a deleted file and shuts out nobody, so lock
            // whatever is at the path now.
            let (lock, claim) = loop {
                let lock = open(&key.0)?;
                // After the unit lock, which waits for a removal in progress.
                let claim = open(&claim_path)?;
                if is_at(lock.file(), &key.0)? && is_at(claim.file(), &claim_path)? {
                    break (lock, claim);
                }
            };
            self.claims.lock().unwrap().push(claim);
            locks.insert(key.clone(), lock);
        }

        Ok(key)
    }

    #[instrument(skip(self))]
    pub fn lock(&self, key: &LockKey) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        if let Some(lock) = locks.get(&key) {
            release_to_convert(lock.file());
            flock::lock_exclusive(lock.file())?;
        } else {
            bail!("lock was not found in lock manager: {key}");
        }

        Ok(())
    }

    /// Takes the exclusive lock on `key` if no other Cargo holds it; `Ok(false)` when one does.
    #[instrument(skip(self))]
    pub fn try_lock(&self, key: &LockKey) -> CargoResult<bool> {
        let locks = self.locks.read().unwrap();
        let Some(lock) = locks.get(key) else {
            bail!("lock was not found in lock manager: {key}");
        };
        release_to_convert(lock.file());
        match flock::try_lock_exclusive(lock.file()) {
            Ok(()) => Ok(true),
            Err(std::fs::TryLockError::WouldBlock) => Ok(false),
            Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
        }
    }

    /// Upgrades an existing exclusive lock into a shared lock.
    #[instrument(skip(self))]
    pub fn downgrade_to_shared(&self, key: &LockKey) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        let Some(lock) = locks.get(key) else {
            bail!("lock was not found in lock manager: {key}");
        };
        release_to_convert(lock.file());
        flock::lock_shared(lock.file())?;
        Ok(())
    }

    #[instrument(skip(self))]
    pub fn unlock(&self, key: &LockKey) -> CargoResult<()> {
        let locks = self.locks.read().unwrap();
        if let Some(lock) = locks.get(key) {
            flock::unlock(lock.file())?;
        };

        Ok(())
    }
}

/// Windows does not convert a lock: the shared lock of a handle refuses it the
/// exclusive one, and an exclusive one stays under a new shared one. Drop what
/// the handle holds before it takes another.
fn release_to_convert(file: &File) {
    if cfg!(windows) {
        // An error when it holds nothing.
        let _ = flock::unlock(file);
    }
}

#[derive(Debug, Clone, Hash, Eq, PartialEq)]
pub struct LockKey(PathBuf);

impl LockKey {
    fn from_unit(build_runner: &BuildRunner<'_, '_>, unit: &Unit) -> Self {
        Self(build_runner.files().build_unit_lock(unit))
    }
}

impl Display for LockKey {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.display())
    }
}
