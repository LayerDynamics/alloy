//! Startup-only protection for interpreter chains and mutable pathname aliases.
use std::{
    collections::{BTreeSet, VecDeque},
    ffi::OsStr,
    fs::File,
    io::{self, Read},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    time::Instant,
};

// Bound parsing independently of executable or script size. Ambiguous or deeper
// launch chains fail closed when sandboxed plugins have filesystem write grants.
const HEADER_BYTES: u64 = 4096;
const MAX_CHAIN: usize = 16;

pub(super) fn collect(
    programs: &[PathBuf],
    deadline: Instant,
    cancel: &dyn Fn() -> bool,
) -> io::Result<Vec<PathBuf>> {
    let mut protected = BTreeSet::new();
    for program in programs {
        let mut current = program.clone();
        let mut seen = BTreeSet::new();
        for depth in 0..MAX_CHAIN {
            if cancel() || Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "plugin launch-input audit cancelled or expired",
                ));
            }
            if !current.is_absolute() {
                return Err(invalid("script interpreter must be absolute"));
            }
            current = resolve_protected_path(&current, &mut protected, deadline, cancel)?;
            if !seen.insert(current.clone()) {
                return Err(invalid("script interpreter cycle rejected"));
            }
            protected.insert(current.clone());
            if depth > 0 && current == Path::new("/usr/bin/env").canonicalize()? {
                return Err(invalid(
                    "env script interpreter is dynamic; configure a direct absolute interpreter",
                ));
            }
            if !std::fs::metadata(&current)?.is_file() {
                return Err(invalid("protected launch input must be a regular file"));
            }
            let file = File::open(&current)?;
            if !file.metadata()?.is_file() {
                return Err(invalid("protected launch input must be a regular file"));
            }
            let mut header = Vec::new();
            file.take(HEADER_BYTES).read_to_end(&mut header)?;
            if !header.starts_with(b"#!") {
                break;
            }
            let end = header
                .iter()
                .skip(2)
                .position(|&byte| matches!(byte, b'\n' | b'#'))
                .map(|offset| offset + 2)
                .ok_or_else(|| invalid("script interpreter header missing or too long"))?;
            // XNU separates interpreter fields with space and tab only. Never
            // discard CR/VT/FF or other controls: they can name a distinct file.
            if header[2..end]
                .iter()
                .any(|byte| byte.is_ascii_control() && *byte != b'\t')
            {
                return Err(invalid(
                    "script interpreter header contains control characters",
                ));
            }
            let mut fields = header[2..end]
                .split(|byte| matches!(byte, b' ' | b'\t'))
                .filter(|part| !part.is_empty());
            let interpreter = fields
                .next()
                .ok_or_else(|| invalid("script interpreter missing"))?;
            // An optional argument can itself select another script or a dynamic
            // launcher. Its meaning depends on the interpreter; do not guess.
            if fields.next().is_some() {
                return Err(invalid(
                    "script interpreter arguments are not supported with plugin write grants",
                ));
            }
            current = PathBuf::from(OsStr::from_bytes(interpreter));
            if depth + 1 == MAX_CHAIN {
                return Err(invalid("script interpreter chain exceeds limit"));
            }
        }
    }
    Ok(protected.into_iter().collect())
}

// Unlike canonicalize(), this records intermediate symlink entries too. A
// safe alias may point through a plugin-writable link before reaching a safe
// target. Each encountered entry must therefore be outside every write grant.
fn resolve_protected_path(
    path: &Path,
    protected: &mut BTreeSet<PathBuf>,
    deadline: Instant,
    cancel: &dyn Fn() -> bool,
) -> io::Result<PathBuf> {
    let mut pending: VecDeque<_> = path
        .components()
        .map(|component| component.as_os_str().to_owned())
        .collect();
    let mut resolved = PathBuf::new();
    let mut links = 0;
    while let Some(component) = pending.pop_front() {
        if cancel() || Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "plugin launch-input audit cancelled or expired",
            ));
        }
        match component.as_bytes() {
            b"/" => {
                resolved = PathBuf::from("/");
                continue;
            }
            b"." => continue,
            b".." => {
                resolved.pop();
                continue;
            }
            _ => {}
        }
        let entry = resolved.join(component);
        let metadata = std::fs::symlink_metadata(&entry)?;
        protected.insert(entry.clone());
        if metadata.file_type().is_symlink() {
            links += 1;
            if links > 64 {
                return Err(invalid("script interpreter symlink chain exceeds limit"));
            }
            let target = std::fs::read_link(&entry)?;
            let mut replacement: VecDeque<_> = target
                .components()
                .map(|component| component.as_os_str().to_owned())
                .collect();
            replacement.append(&mut pending);
            pending = replacement;
        } else {
            if !pending.is_empty() && !metadata.is_dir() {
                return Err(invalid("launch input path ancestor is not a directory"));
            }
            // Normalize physical spelling, including case, only after proving
            // this entry is not a link. Ancestors have already been resolved.
            resolved = entry.canonicalize()?;
            protected.insert(resolved.clone());
        }
    }
    Ok(resolved)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}
