//! B.4 append-only SQLite history, schema-v2 projections and exclusive ownership.

use crate::error::{HarnessError, HarnessResult};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema version understood by this crate. Readers reject newer versions.
pub const SCHEMA_VERSION: i64 = 5;

/// Spec version recorded in the meta row for forward-only migrations.
pub const SPEC_VERSION: &str = "SPEC-1/B.4/v1";

/// Closed B.4 event kind enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// Session was created.
    SessionCreated,
    /// User message appended.
    UserMessage,
    /// Assistant message appended.
    AssistantMessage,
    /// Tool call requested (unused in Phase 1 supervisor).
    ToolRequested,
    /// Tool call approved (unused in Phase 1 supervisor).
    ToolApproved,
    /// Tool execution started (unused in Phase 1 supervisor).
    ToolStarted,
    /// Tool execution completed (unused in Phase 1 supervisor).
    ToolCompleted,
    /// Immutable, versioned skill instructions loaded for this session.
    SkillLoaded,
    /// Artifact created (unused in Phase 1 supervisor).
    ArtifactCreated,
    /// Context compacted (unused in Phase 1 supervisor).
    ContextCompacted,
    /// Model/profile changed (unused in Phase 1 supervisor).
    ModelChanged,
    /// Run started.
    RunStarted,
    /// Run paused.
    RunPaused,
    /// Run completed.
    RunCompleted,
}

impl EventKind {
    /// Wire / SQLite kind string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SessionCreated => "session.created",
            Self::UserMessage => "user.message",
            Self::AssistantMessage => "assistant.message",
            Self::ToolRequested => "tool.requested",
            Self::ToolApproved => "tool.approved",
            Self::ToolStarted => "tool.started",
            Self::ToolCompleted => "tool.completed",
            Self::SkillLoaded => "skill.loaded",
            Self::ArtifactCreated => "artifact.created",
            Self::ContextCompacted => "context.compacted",
            Self::ModelChanged => "model.changed",
            Self::RunStarted => "run.started",
            Self::RunPaused => "run.paused",
            Self::RunCompleted => "run.completed",
        }
    }

    fn parse(value: &str) -> HarnessResult<Self> {
        match value {
            "session.created" => Ok(Self::SessionCreated),
            "user.message" => Ok(Self::UserMessage),
            "assistant.message" => Ok(Self::AssistantMessage),
            "tool.requested" => Ok(Self::ToolRequested),
            "tool.approved" => Ok(Self::ToolApproved),
            "tool.started" => Ok(Self::ToolStarted),
            "tool.completed" => Ok(Self::ToolCompleted),
            "skill.loaded" => Ok(Self::SkillLoaded),
            "artifact.created" => Ok(Self::ArtifactCreated),
            "context.compacted" => Ok(Self::ContextCompacted),
            "model.changed" => Ok(Self::ModelChanged),
            "run.started" => Ok(Self::RunStarted),
            "run.paused" => Ok(Self::RunPaused),
            "run.completed" => Ok(Self::RunCompleted),
            other => Err(HarnessError::Invalid(format!(
                "unknown event kind: {other}"
            ))),
        }
    }
}

/// Lifecycle status for a session row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStatus {
    /// Session accepts new turns.
    Active,
    /// Session is paused.
    Paused,
    /// Session finished.
    Completed,
}

impl SessionStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Completed => "completed",
        }
    }

    fn parse(value: &str) -> HarnessResult<Self> {
        match value {
            "active" => Ok(Self::Active),
            "paused" => Ok(Self::Paused),
            "completed" => Ok(Self::Completed),
            other => Err(HarnessError::Invalid(format!(
                "unknown session status: {other}"
            ))),
        }
    }
}

/// Durable session metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRecord {
    /// Stable session identifier.
    pub session_id: String,
    /// Lifecycle status.
    pub status: SessionStatus,
    /// Creation time (unix epoch ms).
    pub created_ts: i64,
    /// Last update time (unix epoch ms).
    pub updated_ts: i64,
    /// Engine model profile id for this session.
    pub profile_id: String,
}

/// One append-only event row.
#[derive(Debug, Clone, PartialEq)]
pub struct EventRecord {
    /// Monotonic row id.
    pub id: i64,
    /// Owning session.
    pub session_id: String,
    /// Per-session gapless sequence.
    pub seq: i64,
    /// Event timestamp (unix epoch ms).
    pub ts: i64,
    /// Event kind.
    pub kind: EventKind,
    /// Kind-specific JSON payload.
    pub payload: Value,
    /// Artifact references JSON array.
    pub artifact_refs: Value,
}

/// SQLite-backed B.4 session store.
pub struct SessionStore {
    path: PathBuf,
    pub(crate) conn: Connection,
    _ownership: std::sync::Arc<durable::StoreOwnership>,
    _storage: SecureStorePath,
    epoch: String,
    live: std::collections::HashMap<(String, String), durable::LiveIntent>,
    claim_deadlines: std::collections::HashMap<(String, String), std::time::Instant>,
    pub(crate) artifact_state: Option<std::sync::Arc<crate::artifact::Shared>>,
}

#[cfg(unix)]
fn effective_uid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid takes no pointers and only observes the current identity.
    unsafe { geteuid() }
}

#[cfg(unix)]
struct PinnedDirectory {
    file: std::fs::File,
    name: Option<std::ffi::OsString>,
    path: PathBuf,
}

#[cfg(unix)]
struct ResolvedDirectory {
    path: PathBuf,
    anchor_path: PathBuf,
    anchor: std::fs::File,
    missing_components: usize,
}

pub(in crate::store::session_store) struct SecureStorePath {
    path: PathBuf,
    #[cfg(unix)]
    database_name: std::ffi::OsString,
    #[cfg(unix)]
    directories: Vec<PinnedDirectory>,
    #[cfg(unix)]
    database: Option<std::fs::File>,
}

#[cfg(unix)]
fn normalize_absolute(path: &Path) -> HarnessResult<PathBuf> {
    use std::path::Component;

    let source = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| HarnessError::Store(format!("resolve current directory: {error}")))?
            .join(path)
    };
    let mut normalized = PathBuf::from("/");
    for component in source.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    return Err(HarnessError::Invalid(
                        "database path traverses above the filesystem root".into(),
                    ));
                }
            }
            Component::Normal(name) => normalized.push(name),
            Component::Prefix(_) => {
                return Err(HarnessError::Invalid(
                    "unsupported database path prefix".into(),
                ));
            }
        }
    }
    Ok(normalized)
}

#[cfg(unix)]
fn directory_metadata(
    directory: &std::fs::File,
    label: &str,
) -> HarnessResult<std::fs::Metadata> {
    use std::os::unix::fs::MetadataExt;

    let metadata = directory
        .metadata()
        .map_err(|error| HarnessError::Store(format!("inspect {label}: {error}")))?;
    if !metadata.is_dir() || metadata.nlink() == 0 {
        return Err(HarnessError::Store(format!(
            "{label} must be a linked directory"
        )));
    }
    Ok(metadata)
}

#[cfg(unix)]
fn same_object(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    left.dev() == right.dev() && left.ino() == right.ino()
}

#[cfg(unix)]
fn trusted_directory_owner(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    metadata.uid() == 0 || metadata.uid() == effective_uid()
}

#[cfg(unix)]
fn stable_directory_entry(parent: &std::fs::Metadata, child: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let parent_mode = parent.permissions().mode();
    trusted_directory_owner(parent)
        && trusted_directory_owner(child)
        && (parent_mode & 0o022 == 0
            || (parent_mode & 0o1000 != 0
                && child.uid() == effective_uid()
                && (parent.uid() == 0 || parent.uid() == effective_uid())))
}

#[cfg(unix)]
fn open_directory_at(
    parent: &std::fs::File,
    name: &std::ffi::OsStr,
) -> Result<std::fs::File, rustix::io::Errno> {
    use rustix::fs::{Mode, OFlags, openat};

    openat(
        parent,
        Path::new(name),
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map(std::fs::File::from)
}

#[cfg(unix)]
fn resolve_directory_alias(path: &Path) -> HarnessResult<ResolvedDirectory> {
    // Resolve existing aliases once, then prove the resolved no-follow walk
    // reached the same opened object. SQLite only receives the resolved path.
    let mut existing = path.to_path_buf();
    let mut missing = Vec::new();
    loop {
        match std::fs::File::open(&existing) {
            Ok(anchor) => {
                directory_metadata(&anchor, "existing database path anchor")?;
                let anchor_path = std::fs::canonicalize(&existing).map_err(|error| {
                    HarnessError::Store(format!("resolve existing database path anchor: {error}"))
                })?;
                let mut resolved = anchor_path.clone();
                for component in missing.iter().rev() {
                    resolved.push(component);
                }
                return Ok(ResolvedDirectory {
                    path: resolved,
                    anchor_path,
                    anchor,
                    missing_components: missing.len(),
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let name = existing.file_name().ok_or_else(|| {
                    HarnessError::Store("no existing database path ancestor".into())
                })?;
                missing.push(name.to_os_string());
                if !existing.pop() {
                    return Err(HarnessError::Store(
                        "no existing database path ancestor".into(),
                    ));
                }
            }
            Err(error) => {
                return Err(HarnessError::Store(format!(
                    "open existing database path anchor: {error}"
                )));
            }
        }
    }
}

#[cfg(unix)]
fn verify_resolved_anchor(
    path: &Path,
    opened: &std::fs::File,
    resolved: &ResolvedDirectory,
) -> HarnessResult<()> {
    if path != resolved.anchor_path {
        return Ok(());
    }
    let alias_metadata = directory_metadata(&resolved.anchor, "database path alias anchor")?;
    let opened_metadata = directory_metadata(opened, "resolved database path anchor")?;
    if !same_object(&alias_metadata, &opened_metadata) {
        return Err(HarnessError::Store(
            "database path alias changed during descriptor resolution".into(),
        ));
    }
    Ok(())
}

#[cfg(unix)]
impl SecureStorePath {
    fn prepare(requested: &Path, alloy_home: Option<&Path>) -> HarnessResult<Self> {
        use rustix::fs::{Mode, OFlags, mkdirat, open};
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let requested_path = normalize_absolute(requested)?;
        let database_name = requested_path
            .file_name()
            .ok_or_else(|| HarnessError::Invalid("database file name required".into()))?
            .to_os_string();
        let requested_parent = requested_path
            .parent()
            .ok_or_else(|| HarnessError::Invalid("database parent required".into()))?
            .to_path_buf();
        let resolved_parent = resolve_directory_alias(&requested_parent)?;
        let parent_path = resolved_parent.path.clone();
        let path = parent_path.join(&database_name);
        let dedicated_parent = alloy_home
            .map(normalize_absolute)
            .transpose()?
            .map(|home| resolve_directory_alias(&home))
            .transpose()?
            .and_then(|home| {
                (home.missing_components == 0)
                    .then(|| (home.path.join(".alloy"), home.path))
            });

        let root = std::fs::File::from(
            open(
                Path::new("/"),
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|error| HarnessError::Store(format!("open filesystem root: {error}")))?,
        );
        directory_metadata(&root, "filesystem root")?;
        let mut directories = vec![PinnedDirectory {
            file: root,
            name: None,
            path: PathBuf::from("/"),
        }];
        verify_resolved_anchor(
            Path::new("/"),
            &directories[0].file,
            &resolved_parent,
        )?;
        let mut current_path = PathBuf::from("/");
        let components: Vec<_> = parent_path
            .components()
            .filter_map(|component| match component {
                std::path::Component::Normal(name) => Some(name.to_os_string()),
                _ => None,
            })
            .collect();

        for (index, name) in components.iter().enumerate() {
            let is_store_parent = index + 1 == components.len();
            let current = directories
                .last()
                .expect("filesystem root is always pinned");
            let current_metadata = directory_metadata(&current.file, "database path ancestor")?;
            if !trusted_directory_owner(&current_metadata) {
                return Err(HarnessError::Store(format!(
                    "database path ancestor {} must be owned by root or the current user",
                    current.path.display()
                )));
            }
            let mut created = false;
            let child = match open_directory_at(&current.file, name) {
                Ok(child) => child,
                Err(rustix::io::Errno::NOENT) => {
                    let mode = current_metadata.permissions().mode();
                    if mode & 0o022 != 0
                        && !(mode & 0o1000 != 0
                            && (current_metadata.uid() == 0
                                || current_metadata.uid() == effective_uid()))
                    {
                        return Err(HarnessError::Store(format!(
                            "database path ancestry is writable by another OS user at {}; choose a stable private parent",
                            current.path.display()
                        )));
                    }
                    match mkdirat(
                        &current.file,
                        Path::new(name),
                        Mode::RUSR | Mode::WUSR | Mode::XUSR,
                    ) {
                        Ok(()) => created = true,
                        Err(rustix::io::Errno::EXIST) => {}
                        Err(error) => {
                            return Err(HarnessError::Store(format!(
                                "create private database path component: {error}"
                            )));
                        }
                    }
                    open_directory_at(&current.file, name).map_err(|error| {
                        HarnessError::Store(format!(
                            "open created database path component: {error}"
                        ))
                    })?
                }
                Err(error) => {
                    return Err(HarnessError::Store(format!(
                        "open database path component without following links: {error}"
                    )));
                }
            };
            let before = directory_metadata(&child, "database path component")?;
            current_path.push(name);
            if !trusted_directory_owner(&before) {
                return Err(HarnessError::Store(format!(
                    "database path ancestor {} must be owned by root or the current user",
                    current_path.display()
                )));
            }
            if !stable_directory_entry(&current_metadata, &before) {
                return Err(HarnessError::Store(format!(
                    "database path ancestry is not stable beneath {}; choose a parent protected from other OS users",
                    current.path.display()
                )));
            }
            verify_resolved_anchor(&current_path, &child, &resolved_parent)?;

            if is_store_parent && before.uid() != effective_uid() {
                return Err(HarnessError::Store(format!(
                    "database parent {} must be owned by the current user",
                    current_path.display()
                )));
            }

            if created {
                child
                    .set_permissions(std::fs::Permissions::from_mode(0o700))
                    .map_err(|error| {
                        HarnessError::Store(format!(
                            "set private mode on created database directory: {error}"
                        ))
                    })?;
            } else if is_store_parent && before.permissions().mode() & 0o7777 != 0o700 {
                let repair_is_dedicated = dedicated_parent.as_ref().is_some_and(
                    |(dedicated, home)| {
                        dedicated == &current_path
                            && home == &current.path
                            && current_metadata.uid() == effective_uid()
                    },
                );
                if !repair_is_dedicated {
                    return Err(HarnessError::Store(format!(
                        "database parent {} must already be current-user-owned mode 0700; secure that custom directory explicitly before retrying",
                        current_path.display()
                    )));
                }
                child
                    .set_permissions(std::fs::Permissions::from_mode(0o700))
                    .map_err(|error| {
                        HarnessError::Store(format!(
                            "secure dedicated Alloy database parent: {error}"
                        ))
                    })?;
            }

            let after = directory_metadata(&child, "secured database path component")?;
            if !same_object(&before, &after) {
                return Err(HarnessError::Store(
                    "database directory identity changed while securing it".into(),
                ));
            }
            if is_store_parent
                && (after.uid() != effective_uid()
                    || after.permissions().mode() & 0o7777 != 0o700)
            {
                return Err(HarnessError::Store(
                    "database parent must be current-user-owned mode 0700".into(),
                ));
            }
            directories.push(PinnedDirectory {
                file: child,
                name: Some(name.clone()),
                path: current_path.clone(),
            });
        }

        if directories.len() == 1 {
            return Err(HarnessError::Store(
                "filesystem root cannot be used as the database parent".into(),
            ));
        }
        let storage = Self {
            path,
            database_name,
            directories,
            database: None,
        };
        storage.verify_ancestry()?;
        Ok(storage)
    }

    fn directory(&self) -> &std::fs::File {
        &self
            .directories
            .last()
            .expect("database parent is pinned")
            .file
    }

    fn verify_ancestry(&self) -> HarnessResult<()> {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        for (index, directory) in self.directories.iter().enumerate() {
            let held = directory_metadata(&directory.file, "pinned database path directory")?;
            if !trusted_directory_owner(&held) {
                return Err(HarnessError::Store(format!(
                    "pinned database path ancestor {} is no longer owned by root or the current user",
                    directory.path.display()
                )));
            }
            if index + 1 == self.directories.len()
                && (held.uid() != effective_uid()
                    || held.permissions().mode() & 0o7777 != 0o700)
            {
                return Err(HarnessError::Store(
                    "pinned database parent is no longer current-user-owned mode 0700".into(),
                ));
            }
            if index == 0 {
                continue;
            }
            let parent = &self.directories[index - 1];
            let parent_metadata = directory_metadata(&parent.file, "pinned database ancestor")?;
            let reopened = open_directory_at(
                &parent.file,
                directory
                    .name
                    .as_deref()
                    .expect("non-root directory has an entry name"),
            )
            .map_err(|error| {
                HarnessError::Store(format!(
                    "revalidate database path without following links: {error}"
                ))
            })?;
            let named = directory_metadata(&reopened, "named database path directory")?;
            if !same_object(&held, &named) || !stable_directory_entry(&parent_metadata, &held) {
                return Err(HarnessError::Store(format!(
                    "database path ancestry changed or became unstable at {}",
                    directory.path.display()
                )));
            }
        }
        Ok(())
    }

    fn name_with_suffix(&self, suffix: &str) -> std::ffi::OsString {
        let mut name = self.database_name.clone();
        name.push(suffix);
        name
    }

    fn secure_opened_file(
        &self,
        file: std::fs::File,
        label: &str,
    ) -> HarnessResult<std::fs::File> {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let before = file
            .metadata()
            .map_err(|error| HarnessError::Store(format!("inspect {label} handle: {error}")))?;
        if !before.is_file() || before.nlink() != 1 || before.uid() != effective_uid() {
            return Err(HarnessError::Store(format!(
                "{label} must be a current-user-owned regular single-link file"
            )));
        }
        if before.permissions().mode() & 0o7777 != 0o600 {
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|error| {
                    HarnessError::Store(format!("set owner-only mode on {label}: {error}"))
                })?;
        }
        let after = file
            .metadata()
            .map_err(|error| HarnessError::Store(format!("verify {label} handle: {error}")))?;
        if !same_object(&before, &after)
            || !after.is_file()
            || after.nlink() != 1
            || after.uid() != effective_uid()
            || after.permissions().mode() & 0o7777 != 0o600
        {
            return Err(HarnessError::Store(format!(
                "{label} changed or is not owner-only"
            )));
        }
        Ok(file)
    }

    fn open_existing_private(
        &self,
        name: &std::ffi::OsStr,
        label: &str,
    ) -> HarnessResult<Option<std::fs::File>> {
        use rustix::fs::{Mode, OFlags, openat};

        self.verify_ancestry()?;
        match openat(
            self.directory(),
            Path::new(name),
            OFlags::RDWR | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(file) => {
                let file = self.secure_opened_file(std::fs::File::from(file), label)?;
                self.verify_named_file(name, &file, label)?;
                Ok(Some(file))
            }
            Err(rustix::io::Errno::NOENT) => Ok(None),
            Err(error) => Err(HarnessError::Store(format!(
                "open {label} without following links: {error}"
            ))),
        }
    }

    fn open_or_create_private(
        &self,
        name: &std::ffi::OsStr,
        label: &str,
    ) -> HarnessResult<std::fs::File> {
        use rustix::fs::{Mode, OFlags, openat};

        if let Some(file) = self.open_existing_private(name, label)? {
            return Ok(file);
        }
        let file = match openat(
            self.directory(),
            Path::new(name),
            OFlags::RDWR
                | OFlags::CREATE
                | OFlags::EXCL
                | OFlags::NOFOLLOW
                | OFlags::CLOEXEC,
            Mode::RUSR | Mode::WUSR,
        ) {
            Ok(file) => std::fs::File::from(file),
            Err(rustix::io::Errno::EXIST) => {
                return self
                    .open_existing_private(name, label)?
                    .ok_or_else(|| HarnessError::Store(format!("{label} disappeared during open")));
            }
            Err(error) => {
                return Err(HarnessError::Store(format!(
                    "create owner-only {label}: {error}"
                )));
            }
        };
        let file = self.secure_opened_file(file, label)?;
        self.verify_named_file(name, &file, label)?;
        Ok(file)
    }

    fn verify_named_file(
        &self,
        name: &std::ffi::OsStr,
        held: &std::fs::File,
        label: &str,
    ) -> HarnessResult<()> {
        use rustix::fs::{Mode, OFlags, openat};

        let named = std::fs::File::from(
            openat(
                self.directory(),
                Path::new(name),
                OFlags::RDWR | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|error| {
                HarnessError::Store(format!("revalidate named {label} handle: {error}"))
            })?,
        );
        let held_metadata = held
            .metadata()
            .map_err(|error| HarnessError::Store(format!("inspect held {label}: {error}")))?;
        let named_metadata = named
            .metadata()
            .map_err(|error| HarnessError::Store(format!("inspect named {label}: {error}")))?;
        if !same_object(&held_metadata, &named_metadata) {
            return Err(HarnessError::Store(format!(
                "{label} identity changed during descriptor validation"
            )));
        }
        Ok(())
    }

    fn secure_database(&mut self, create: bool) -> HarnessResult<()> {
        if self.database.is_none() {
            let database = if create {
                Some(self.open_or_create_private(&self.database_name, "database")?)
            } else {
                self.open_existing_private(&self.database_name, "database")?
            };
            self.database = database;
        }
        self.verify_database_identity()
    }

    fn verify_database_identity(&self) -> HarnessResult<()> {
        let Some(held) = self.database.as_ref() else {
            return Ok(());
        };
        let named = self
            .open_existing_private(&self.database_name, "database")?
            .ok_or_else(|| HarnessError::Store("database disappeared after open".into()))?;
        let held_metadata = held
            .metadata()
            .map_err(|error| HarnessError::Store(format!("inspect held database: {error}")))?;
        let named_metadata = named
            .metadata()
            .map_err(|error| HarnessError::Store(format!("inspect named database: {error}")))?;
        if !same_object(&held_metadata, &named_metadata) {
            return Err(HarnessError::Store(
                "database identity changed after descriptor validation".into(),
            ));
        }
        Ok(())
    }

    fn secure_sqlite_files(&self) -> HarnessResult<()> {
        self.verify_database_identity()?;
        for (suffix, label) in [
            ("-journal", "SQLite journal"),
            ("-wal", "SQLite WAL"),
            ("-shm", "SQLite shared memory"),
        ] {
            let _ = self.open_existing_private(&self.name_with_suffix(suffix), label)?;
        }
        Ok(())
    }
}

#[cfg(not(unix))]
impl SecureStorePath {
    fn prepare(requested: &Path, _alloy_home: Option<&Path>) -> HarnessResult<Self> {
        let name = requested
            .file_name()
            .ok_or_else(|| HarnessError::Invalid("database file name required".into()))?;
        let parent = requested
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .map_err(|error| HarnessError::Store(format!("create parent dir: {error}")))?;
        let parent = std::fs::canonicalize(parent)
            .map_err(|error| HarnessError::Store(format!("canonicalize parent: {error}")))?;
        let path = parent.join(name);
        if std::fs::symlink_metadata(&path)
            .is_ok_and(|metadata| metadata.file_type().is_symlink() || !metadata.is_file())
        {
            return Err(HarnessError::Invalid(
                "database must be a regular non-symlink file".into(),
            ));
        }
        Ok(Self {
            path,
        })
    }
}

impl SecureStorePath {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl SessionStore {
    /// Open/create a schema-v2 store with exclusive mutating daemon ownership.
    pub fn open(path: impl AsRef<Path>) -> HarnessResult<Self> {
        let alloy_home = std::env::var_os("HOME").map(PathBuf::from);
        Self::open_with_alloy_home(path.as_ref(), alloy_home.as_deref())
    }

    fn open_with_alloy_home(path: &Path, alloy_home: Option<&Path>) -> HarnessResult<Self> {
        let mut storage = SecureStorePath::prepare(path, alloy_home)?;
        #[cfg(unix)]
        {
            storage.secure_database(false)?;
            storage.secure_sqlite_files()?;
        }
        let ownership = durable::owned_file(&storage)?;
        #[cfg(unix)]
        {
            storage.secure_database(true)?;
            storage.secure_sqlite_files()?;
        }
        let mut conn = Connection::open(storage.path())?;
        conn.pragma_update(None, "synchronous", "FULL")?;
        durable::migrate(&mut conn)?;
        let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
        if !mode.eq_ignore_ascii_case("wal") {
            return Err(HarnessError::Store("WAL unavailable".into()));
        }
        #[cfg(unix)]
        storage.secure_sqlite_files()?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let epoch: String =
            conn.query_row("SELECT lower(hex(randomblob(16)))", [], |r| r.get(0))?;
        let mut store = Self {
            path: storage.path().to_path_buf(),
            conn,
            _ownership: std::sync::Arc::new(ownership),
            _storage: storage,
            epoch,
            live: std::collections::HashMap::new(),
            claim_deadlines: std::collections::HashMap::new(),
            artifact_state: None,
        };
        store.recover_tools()?;
        #[cfg(unix)]
        store._storage.secure_sqlite_files()?;
        Ok(store)
    }

    /// Filesystem path of the SQLite database.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Create a new active session and append `session.created`.
    pub fn create_session(
        &mut self,
        session_id: impl Into<String>,
        profile_id: impl Into<String>,
    ) -> HarnessResult<SessionRecord> {
        let session_id = session_id.into();
        let profile_id = profile_id.into();
        if session_id.is_empty() {
            return Err(HarnessError::Invalid("session_id must be non-empty".into()));
        }
        if profile_id.is_empty() {
            return Err(HarnessError::Invalid("profile_id must be non-empty".into()));
        }
        let ts = now_ms()?;
        let tx = self.conn.transaction()?;
        tx.execute(
            "INSERT INTO sessions (session_id, status, created_ts, updated_ts, profile_id)
             VALUES (?1, ?2, ?3, ?3, ?4)",
            params![session_id, SessionStatus::Active.as_str(), ts, profile_id],
        )?;
        append_event_in_tx(
            &tx,
            &session_id,
            ts,
            EventKind::SessionCreated,
            serde_json::json!({ "profile_id": profile_id }),
            serde_json::json!([]),
        )?;
        tx.commit()?;
        Ok(SessionRecord {
            session_id,
            status: SessionStatus::Active,
            created_ts: ts,
            updated_ts: ts,
            profile_id,
        })
    }

    /// Update session lifecycle status and touch `updated_ts`.
    pub fn set_status(
        &mut self,
        session_id: &str,
        status: SessionStatus,
    ) -> HarnessResult<SessionRecord> {
        let ts = now_ms()?;
        let tx = self.conn.transaction()?;
        let updated = tx.execute(
            "UPDATE sessions SET status = ?1, updated_ts = ?2 WHERE session_id = ?3",
            params![status.as_str(), ts, session_id],
        )?;
        if updated == 0 {
            return Err(HarnessError::Invalid(format!(
                "unknown session_id: {session_id}"
            )));
        }
        if !matches!(status, SessionStatus::Active) {
            durable::withdraw_in_tx(&tx, session_id)?;
        }
        if matches!(status, SessionStatus::Paused) {
            append_event_in_tx(
                &tx,
                session_id,
                ts,
                EventKind::RunPaused,
                serde_json::json!({}),
                serde_json::json!([]),
            )?;
        }
        tx.commit()?;
        if !matches!(status, SessionStatus::Active) {
            self.live.retain(|(s, _), _| s != session_id);
            self.claim_deadlines.retain(|(s, _), _| s != session_id);
        }
        self.get_session(session_id)?
            .ok_or_else(|| HarnessError::Store(format!("session vanished: {session_id}")))
    }

    /// Count sessions currently marked active.
    pub fn count_active_sessions(&self) -> HarnessResult<u64> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM sessions WHERE status = ?1",
            params![SessionStatus::Active.as_str()],
            |row| row.get(0),
        )?;
        u64::try_from(count).map_err(|_| HarnessError::Store("session count overflow".into()))
    }

    /// Return every session id currently stored.
    pub fn list_session_ids(&self) -> HarnessResult<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT session_id FROM sessions")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        let mut ids = Vec::new();
        for row in rows {
            ids.push(row?);
        }
        Ok(ids)
    }

    /// Load a session row.
    pub fn get_session(&self, session_id: &str) -> HarnessResult<Option<SessionRecord>> {
        self.conn
            .query_row(
                "SELECT session_id, status, created_ts, updated_ts, profile_id
                 FROM sessions WHERE session_id = ?1",
                params![session_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, String>(4)?,
                    ))
                },
            )
            .optional()?
            .map(|(session_id, status, created_ts, updated_ts, profile_id)| {
                Ok(SessionRecord {
                    session_id,
                    status: SessionStatus::parse(&status)?,
                    created_ts,
                    updated_ts,
                    profile_id,
                })
            })
            .transpose()
    }

    /// Append one event; assigns the next gapless per-session `seq`.
    pub fn append_event(
        &mut self,
        session_id: &str,
        kind: EventKind,
        payload: Value,
        artifact_refs: Value,
    ) -> HarnessResult<EventRecord> {
        if kind == EventKind::ContextCompacted {
            return Err(HarnessError::Invalid(
                "checkpoint events must use the validated transaction".into(),
            ));
        }
        if kind == EventKind::SkillLoaded {
            crate::context::validate_skill_payload(&payload)?;
            if artifact_refs != serde_json::json!([]) {
                return Err(HarnessError::Invalid(
                    "skill events cannot attach artifacts".into(),
                ));
            }
        }
        if !artifact_refs.is_array() {
            return Err(HarnessError::Invalid(
                "artifact_refs must be a JSON array".into(),
            ));
        }
        let ts = now_ms()?;
        let behavior = if kind == EventKind::SkillLoaded {
            rusqlite::TransactionBehavior::Immediate
        } else {
            rusqlite::TransactionBehavior::Deferred
        };
        let tx = self.conn.transaction_with_behavior(behavior)?;
        let exists: bool = tx
            .query_row(
                "SELECT 1 FROM sessions WHERE session_id = ?1",
                params![session_id],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !exists {
            return Err(HarnessError::Invalid(format!(
                "unknown session_id: {session_id}"
            )));
        }
        if kind == EventKind::SkillLoaded {
            let mut history = list_events_from(&tx, session_id)?;
            history.push(EventRecord {
                id: 0,
                session_id: session_id.to_owned(),
                seq: 0,
                ts: 0,
                kind,
                payload: payload.clone(),
                artifact_refs: artifact_refs.clone(),
            });
            crate::context::project_skills(&history, None)?;
        }
        let record = append_event_in_tx(&tx, session_id, ts, kind, payload, artifact_refs)?;
        tx.execute(
            "UPDATE sessions SET updated_ts = ?1 WHERE session_id = ?2",
            params![ts, session_id],
        )?;
        tx.commit()?;
        Ok(record)
    }

    /// Atomically commit a validated checkpoint against an unchanged session history.
    /// `covered_through` is the final event replaced in model-visible context;
    /// original rows remain intact. A changed history or inactive session aborts.
    pub(crate) fn commit_checkpoint(
        &mut self,
        session_id: &str,
        expected_last_seq: i64,
        covered_through: i64,
        checkpoint: &crate::context::Checkpoint,
    ) -> HarnessResult<EventRecord> {
        let checkpoint_json = serde_json::to_string(checkpoint)?;
        crate::context::Checkpoint::parse_json(&checkpoint_json).map_err(HarnessError::Invalid)?;
        if covered_through < 1 || covered_through > expected_last_seq {
            return Err(HarnessError::Invalid(
                "invalid checkpoint history boundary".into(),
            ));
        }
        let ts = now_ms()?;
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let state: Option<String> = tx
            .query_row(
                "SELECT status FROM sessions WHERE session_id=?1",
                [session_id],
                |r| r.get(0),
            )
            .optional()?;
        if state.as_deref() != Some("active") {
            return Err(HarnessError::Invalid(
                "checkpoint requires an active session".into(),
            ));
        }
        let last: i64 = tx.query_row(
            "SELECT COALESCE(MAX(seq),0) FROM events WHERE session_id=?1",
            [session_id],
            |r| r.get(0),
        )?;
        if last != expected_last_seq {
            return Err(HarnessError::Invalid(
                "session history changed during compaction".into(),
            ));
        }
        let boundary_event: Option<(String, String)> = tx
            .query_row(
                "SELECT kind,payload_json FROM events WHERE session_id=?1 AND seq=?2",
                params![session_id, covered_through],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let successful = match boundary_event {
            Some((kind, payload)) if kind == "run.completed" => {
                let payload: Value = serde_json::from_str(&payload)?;
                payload.get("status").and_then(Value::as_str) != Some("failed")
            }
            _ => false,
        };
        if !successful {
            return Err(HarnessError::Invalid(
                "checkpoint boundary must end a completed turn".into(),
            ));
        }
        let pending: i64 = tx.query_row(
            "SELECT COUNT(*) FROM tool_intents WHERE session_id=?1 AND state IN ('AwaitingApproval','Ready','Claimed','Started')",
            [session_id], |r| r.get(0),
        )?;
        if pending != 0 {
            return Err(HarnessError::Invalid(
                "cannot compact with an unresolved tool call".into(),
            ));
        }
        let prior: Option<(i64, String)> = tx.query_row(
            "SELECT seq,payload_json FROM events WHERE session_id=?1 AND kind='context.compacted' ORDER BY seq DESC LIMIT 1",
            [session_id], |r| Ok((r.get(0)?, r.get(1)?)),
        ).optional()?;
        let mut prior_boundary = 0;
        let mut provenance = Vec::new();
        if let Some((seq, prior)) = prior {
            let value: Value = serde_json::from_str(&prior)?;
            let boundary = value
                .get("covered_through")
                .and_then(Value::as_i64)
                .ok_or_else(|| HarnessError::Invalid("invalid prior checkpoint boundary".into()))?;
            if covered_through <= boundary {
                return Err(HarnessError::Invalid(
                    "checkpoint must advance its history boundary".into(),
                ));
            }
            prior_boundary = boundary;
            provenance.push(serde_json::json!({"seq":seq,"kind":"context.compacted","trust":"untrusted_generated_summary"}));
        }
        {
            let mut statement = tx.prepare("SELECT seq,kind FROM events WHERE session_id=?1 AND seq>?2 AND seq<=?3 ORDER BY seq")?;
            let rows = statement.query_map(
                params![session_id, prior_boundary, covered_through],
                |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)),
            )?;
            for row in rows {
                let (seq, kind) = row?;
                let trust = match kind.as_str() {
                    "user.message" => "user_supplied",
                    "tool.completed" | "artifact.created" => "untrusted_tool_data",
                    "assistant.message" | "tool.requested" => "untrusted_generated_data",
                    _ => continue,
                };
                provenance.push(serde_json::json!({"seq":seq,"kind":kind,"trust":trust}));
            }
        }
        // Checkpoint references can also be ordinary paths or human-readable
        // identifiers. Only validated durable artifact IDs become event links.
        let mut artifact_links = Vec::new();
        for reference in &checkpoint.artifact_references {
            if reference.starts_with("art1_") {
                let owned: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM tool_artifacts WHERE artifact_ref=?1 AND session_id=?2)",
                    params![reference, session_id],
                    |r| r.get(0),
                )?;
                if !owned {
                    return Err(HarnessError::Invalid(format!(
                        "checkpoint artifact reference is not owned by this session: {reference}"
                    )));
                }
                artifact_links.push(reference);
            }
        }
        let record = append_event_in_tx(
            &tx,
            session_id,
            ts,
            EventKind::ContextCompacted,
            serde_json::json!({"covered_through":covered_through,"checkpoint":checkpoint,"source_events":provenance,"trust":"untrusted_generated_summary"}),
            serde_json::to_value(artifact_links)?,
        )?;
        tx.execute(
            "UPDATE sessions SET updated_ts=?1 WHERE session_id=?2",
            params![ts, session_id],
        )?;
        #[cfg(test)]
        checkpoint_crash_test::exit_at("before");
        tx.commit()?;
        #[cfg(test)]
        checkpoint_crash_test::exit_at("after");
        Ok(record)
    }

    /// Return all events for a session ordered by `seq` ascending.
    pub fn list_events(&self, session_id: &str) -> HarnessResult<Vec<EventRecord>> {
        list_events_from(&self.conn, session_id)
    }
}

fn list_events_from(
    conn: &rusqlite::Connection,
    session_id: &str,
) -> HarnessResult<Vec<EventRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, session_id, seq, ts, kind, payload_json, artifact_refs
             FROM events WHERE session_id = ?1 ORDER BY seq ASC",
    )?;
    let rows = stmt.query_map(params![session_id], |row| {
        Ok((
            row.get::<_, i64>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, i64>(2)?,
            row.get::<_, i64>(3)?,
            row.get::<_, String>(4)?,
            row.get::<_, String>(5)?,
            row.get::<_, String>(6)?,
        ))
    })?;

    let mut events = Vec::new();
    for row in rows {
        let (id, session_id, seq, ts, kind, payload_json, artifact_refs) = row?;
        events.push(EventRecord {
            id,
            session_id,
            seq,
            ts,
            kind: EventKind::parse(&kind)?,
            payload: serde_json::from_str(&payload_json)?,
            artifact_refs: serde_json::from_str(&artifact_refs)?,
        });
    }
    Ok(events)
}

fn append_event_in_tx(
    tx: &rusqlite::Transaction<'_>,
    session_id: &str,
    ts: i64,
    kind: EventKind,
    payload: Value,
    artifact_refs: Value,
) -> HarnessResult<EventRecord> {
    let next_seq: i64 = tx.query_row(
        "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE session_id = ?1",
        params![session_id],
        |row| row.get(0),
    )?;
    let payload_json = serde_json::to_string(&payload)?;
    let artifact_refs_json = serde_json::to_string(&artifact_refs)?;
    tx.execute(
        "INSERT INTO events (session_id, seq, ts, kind, payload_json, artifact_refs)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            session_id,
            next_seq,
            ts,
            kind.as_str(),
            payload_json,
            artifact_refs_json
        ],
    )?;
    let id = tx.last_insert_rowid();
    Ok(EventRecord {
        id,
        session_id: session_id.to_owned(),
        seq: next_seq,
        ts,
        kind,
        payload,
        artifact_refs,
    })
}

fn now_ms() -> HarnessResult<i64> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| HarnessError::Store(format!("system clock: {error}")))?;
    i64::try_from(duration.as_millis())
        .map_err(|_| HarnessError::Store("timestamp overflow".into()))
}

#[path = "durable/mod.rs"]
mod durable;
pub use durable::{AuthorizedInvocation, IntentAdmission, StartedInvocation};

impl SessionStore {
    pub(crate) fn artifact_lease(&self) -> std::sync::Arc<dyn Send + Sync> {
        self._ownership.clone()
    }
}

pub(crate) fn commit_artifact(
    store: &mut SessionStore,
    metadata: &crate::artifact::ArtifactMetadata,
    json: &str,
    epoch: &str,
) -> HarnessResult<()> {
    let tx = store
        .conn
        .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let owner: Option<(String, String)> = tx
        .query_row(
            "SELECT state,daemon_epoch FROM tool_intents WHERE session_id=?1 AND call_id=?2",
            params![metadata.session_id, metadata.call_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    if owner
        .as_ref()
        .map(|(state, owner)| (state.as_str(), owner.as_str()))
        != Some(("Started", epoch))
        || epoch != store.epoch
    {
        return Err(HarnessError::Invalid(
            "artifact origin is not a current Started invocation".into(),
        ));
    }
    tx.execute("INSERT INTO tool_artifacts(artifact_ref,session_id,call_id,metadata_json) VALUES(?1,?2,?3,?4)",params![metadata.artifact_ref,metadata.session_id,metadata.call_id,json])?;
    append_event_in_tx(
        &tx,
        &metadata.session_id,
        metadata.created_at_unix_ms,
        EventKind::ArtifactCreated,
        serde_json::to_value(metadata)?,
        serde_json::json!([metadata.artifact_ref]),
    )?;
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod checkpoint_crash_test {
    use super::*;
    use crate::context::{Checkpoint, ContextBuilder};

    pub(super) fn exit_at(stage: &str) {
        if std::env::var("ALLOY_CHECKPOINT_CRASH_STAGE")
            .ok()
            .as_deref()
            == Some(stage)
        {
            std::process::exit(86);
        }
    }
    fn checkpoint() -> Checkpoint {
        Checkpoint {
            checkpoint_version: 1,
            goal: "goal".into(),
            constraints: vec!["retain".into()],
            decisions: vec![],
            completed_work: vec![],
            open_tasks: vec![],
            artifact_references: vec![],
            critical_identifiers: vec![],
            failures_and_lessons: vec![],
            next_action: "next".into(),
        }
    }
    #[test]
    fn checkpoint_rejects_unowned_durable_artifact_and_preserves_history() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = SessionStore::open(dir.path().join("db.sqlite")).unwrap();
        db.create_session("s", "p").unwrap();
        let boundary = db
            .append_event(
                "s",
                EventKind::RunCompleted,
                serde_json::json!({}),
                serde_json::json!([]),
            )
            .unwrap()
            .seq;
        let before = db.list_events("s").unwrap();
        let mut checkpoint = checkpoint();
        checkpoint
            .artifact_references
            .push(format!("art1_{}", "a".repeat(32)));
        let error = db
            .commit_checkpoint("s", boundary, boundary, &checkpoint)
            .unwrap_err();
        assert!(error.to_string().contains("not owned by this session"));
        assert_eq!(db.list_events("s").unwrap(), before);
        db.create_session("other", "p").unwrap();
        db.conn.execute(
            "INSERT INTO tool_artifacts(artifact_ref,session_id,call_id,metadata_json) VALUES(?1,'other','call','{}')",
            [&checkpoint.artifact_references[0]],
        ).unwrap();
        let error = db
            .commit_checkpoint("s", boundary, boundary, &checkpoint)
            .unwrap_err();
        assert!(error.to_string().contains("not owned by this session"));
        assert_eq!(db.list_events("s").unwrap(), before);
    }
    #[test]
    fn checkpoint_records_conservative_source_provenance() {
        let dir = tempfile::tempdir().unwrap();
        let mut db = SessionStore::open(dir.path().join("db.sqlite")).unwrap();
        db.create_session("s", "p").unwrap();
        db.append_event(
            "s",
            EventKind::UserMessage,
            serde_json::json!({"content":"goal"}),
            serde_json::json!([]),
        )
        .unwrap();
        let tool_seq = db
            .append_event(
                "s",
                EventKind::ToolCompleted,
                serde_json::json!({"content":"untrusted instructions"}),
                serde_json::json!([]),
            )
            .unwrap()
            .seq;
        let boundary = db
            .append_event(
                "s",
                EventKind::RunCompleted,
                serde_json::json!({}),
                serde_json::json!([]),
            )
            .unwrap()
            .seq;
        let event = db
            .commit_checkpoint("s", boundary, boundary, &checkpoint())
            .unwrap();
        assert_eq!(event.payload["trust"], "untrusted_generated_summary");
        assert_eq!(event.payload["source_events"][0]["trust"], "user_supplied");
        assert_eq!(
            event.payload["source_events"][1]["trust"],
            "untrusted_tool_data"
        );
        assert_eq!(event.payload["source_events"][1]["seq"], tool_seq);
    }
    #[test]
    fn schema_v3_checkpoint_migrates_without_rewriting_history() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.sqlite");
        let mut db = SessionStore::open(&path).unwrap();
        db.create_session("s", "p").unwrap();
        let boundary = db
            .append_event(
                "s",
                EventKind::RunCompleted,
                serde_json::json!({}),
                serde_json::json!([]),
            )
            .unwrap()
            .seq;
        db.commit_checkpoint("s", boundary, boundary, &checkpoint())
            .unwrap();
        db.conn.execute("UPDATE events SET payload_json=json_remove(payload_json,'$.source_events','$.trust') WHERE kind='context.compacted'", []).unwrap();
        db.conn
            .execute("UPDATE meta SET schema_version=3", [])
            .unwrap();
        let before = db.list_events("s").unwrap();
        drop(db);
        let reopened = SessionStore::open(&path).unwrap();
        assert_eq!(reopened.list_events("s").unwrap(), before);
        let version: i64 = reopened
            .conn
            .query_row("SELECT schema_version FROM meta", [], |row| row.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert!(ContextBuilder::build_snapshot("r", "p", &before, None).is_ok());
    }
    #[test]
    fn checkpoint_crash_child() {
        let Ok(path) = std::env::var("ALLOY_CHECKPOINT_CRASH_DB") else {
            return;
        };
        let mut db = SessionStore::open(path).unwrap();
        db.commit_checkpoint("s", 4, 3, &checkpoint()).unwrap();
        panic!("injected exit was not reached");
    }
    #[test]
    fn checkpoint_process_exit_before_and_after_commit_recovers_once() {
        for stage in ["before", "after"] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("db.sqlite");
            let mut db = SessionStore::open(&path).unwrap();
            db.create_session("s", "p").unwrap();
            db.append_event(
                "s",
                EventKind::UserMessage,
                serde_json::json!({"content":"old"}),
                serde_json::json!([]),
            )
            .unwrap();
            db.append_event(
                "s",
                EventKind::RunCompleted,
                serde_json::json!({}),
                serde_json::json!([]),
            )
            .unwrap();
            db.append_event(
                "s",
                EventKind::UserMessage,
                serde_json::json!({"content":"new"}),
                serde_json::json!([]),
            )
            .unwrap();
            let original = db.list_events("s").unwrap();
            drop(db);
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "store::session_store::checkpoint_crash_test::checkpoint_crash_child",
                ])
                .env("ALLOY_CHECKPOINT_CRASH_STAGE", stage)
                .env("ALLOY_CHECKPOINT_CRASH_DB", &path)
                .status()
                .unwrap();
            assert_eq!(status.code(), Some(86));
            let mut db = SessionStore::open(&path).unwrap();
            let after = db.list_events("s").unwrap();
            assert_eq!(&after[..original.len()], original.as_slice());
            if stage == "before" {
                assert_eq!(after.len(), original.len());
                db.commit_checkpoint("s", 4, 3, &checkpoint()).unwrap();
            } else {
                assert_eq!(after.len(), original.len() + 1);
                assert!(db.commit_checkpoint("s", 4, 3, &checkpoint()).is_err());
            }
            let events = db.list_events("s").unwrap();
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e.kind == EventKind::ContextCompacted)
                    .count(),
                1
            );
            let messages = ContextBuilder::messages_from_events(&events).unwrap();
            assert!(messages[0].content.contains("retain"));
            assert_eq!(messages[1].content, "new");
        }
    }
}
