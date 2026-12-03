//! Startup-only protection for interpreter chains and mutable pathname aliases.
use std::{
    collections::BTreeSet,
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
            // Protect the directory entries used to resolve the original spelling,
            // including symlinks. Protecting only the final target lets a plugin
            // retarget an interpreter symlink without writing that target.
            for entry in current.ancestors() {
                if let (Some(parent), Some(name)) = (entry.parent(), entry.file_name()) {
                    protected.insert(parent.canonicalize()?.join(name));
                }
            }
            current = current.canonicalize()?;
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
                .position(|&byte| byte == b'\n')
                .ok_or_else(|| invalid("script interpreter header missing or too long"))?;
            let mut fields = header[2..end]
                .split(u8::is_ascii_whitespace)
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

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::PermissionDenied, message)
}
