"""Discovery, installation, and resolution of SimpliPy assets.

Manages named assets (such as engine rulesets and test data) that are distributed via
the Hugging Face Hub. Provides helpers to locate the local cache directory
(:func:`get_default_cache_dir`), fetch and parse the asset manifest
(:func:`fetch_manifest`), install and uninstall assets (:func:`install_asset`,
:func:`uninstall_asset`), list installed and available assets (:func:`list_assets`),
and resolve an asset name or local path to a concrete entrypoint file
(:func:`get_path`).
"""
import json
import logging
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import platformdirs
from filelock import FileLock

# Huggingface_hub is imported inside the two functions that
# talk to the hub, never at module scope -- its import chain was 122 ms of a
# 282 ms `import simplipy`, paid by users who only ever call `simplify`. The
# acceptance is structural and tested: hf absent from sys.modules on import.

# --- Configuration ---
# The central manifest file defining all official assets.
_log = logging.getLogger(__name__)

HF_MANIFEST_REPO = "psaegert/simplipy-assets"
HF_MANIFEST_FILENAME = "manifest.json"

AssetType = Literal['engine', 'test-data', 'all']

# The deployment knobs
# (HF_MANIFEST_REPO, ASSET_KEYS, ...) are deliberately undeclared.
__all__ = ['get_path', 'install_asset', 'uninstall_asset', 'list_assets', 'AssetType']


# --- Core Functions ---


def get_default_cache_dir() -> Path:
    """Get the default OS-appropriate cache directory for SimpliPy assets.

    This function determines the standard cache location based on the user's
    operating system, following the XDG Base Directory Specification on Linux.
    It ensures the directory exists, creating it if necessary.

    Returns
    -------
    pathlib.Path
        The path to the cache directory.

    """
    cache_dir = Path(platformdirs.user_cache_dir(appname="simplipy"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def fetch_manifest(repo_id: str | None = None, manifest_filename: str | None = None,
                   revision: str | None = None) -> dict:
    """Download the latest asset manifest from Hugging Face Hub.

    The manifest is a JSON file that contains metadata for all official
    assets, including engines and test data. This function handles
    potential network errors gracefully.

    Parameters
    ----------
    repo_id : str, optional
        The Hugging Face repository ID where the manifest is stored. If None, the default repository ID is used.
    manifest_filename : str, optional
        The filename of the manifest file. If None, the default filename is used.
    revision : str, optional
        The revision of the manifest repository to read the manifest at. If None, its current
        state (``main``).

    Returns
    -------
    dict
        The parsed JSON manifest as a dictionary. Returns an empty dictionary
        if the download fails.

    """
    kwargs = dict(
        repo_id=repo_id or HF_MANIFEST_REPO,
        filename=manifest_filename or HF_MANIFEST_FILENAME,
        repo_type="dataset",
        revision=revision,
    )
    from huggingface_hub import hf_hub_download

    # The online fetch used to be the ONLY path, and
    # only HfHubHTTPError was caught -- a user on a plane with the asset fully
    # installed got 23.5 s of retries and a raw LocalEntryNotFoundError. Any fetch
    # failure (the hub raises several exception families for network/offline states)
    # now falls back to the LAST CACHED manifest copy, so installed assets resolve
    # offline; only a cold cache with no network reaches the empty-manifest failure.
    try:
        manifest_path = hf_hub_download(**kwargs)
        with open(manifest_path, 'r') as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001 -- every failure class falls back to cache
        online_error = e
    try:
        manifest_path = hf_hub_download(**kwargs, local_files_only=True)
        with open(manifest_path, 'r') as f:
            return json.load(f)
    except Exception:
        _log.error("could not download the asset manifest from Hugging Face (%s), and no "
                   "cached copy exists", online_error)
        return {}


def _cached_manifest(repo_id: str | None = None, manifest_filename: str | None = None,
                     revision: str | None = None) -> dict:
    """The last manifest copy in the local hub cache (at ``revision``, or the current one),
    without touching the network, or ``{}`` when there is none (any failure to read it counts as
    none, as in :func:`fetch_manifest`)."""
    from huggingface_hub import hf_hub_download
    try:
        manifest_path = hf_hub_download(
            repo_id=repo_id or HF_MANIFEST_REPO, filename=manifest_filename or HF_MANIFEST_FILENAME,
            repo_type="dataset", revision=revision, local_files_only=True)
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
    except Exception:  # noqa: BLE001 -- no readable cached copy: the caller goes online
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _asset_files_present(local_dir: Path, asset_info: dict) -> bool:
    """Return True iff *every* file of the asset is present locally (a COMPLETE install).

    Checking the whole file set (not just the directory or the entrypoint) is what makes
    concurrent installs safe: a partially-downloaded asset is correctly treated as not-installed.
    Backward-compatible with caches installed before the completeness check existed.
    """
    base = _asset_root(local_dir, asset_info)
    if not base.is_dir():
        return False
    files = asset_info.get('files')
    if not files:
        return _inside(base, asset_info['entrypoint'], 'entrypoint').exists()
    return all(_inside(base, f, 'file name').exists() for f in files)


def _inside(base: Path, rel: Any, what: str) -> Path:
    """The manifest path ``rel`` resolved STRICTLY INSIDE ``base``, or a ``ValueError`` naming
    the field (``what``). The one containment check every path-bearing manifest field passes
    before any filesystem use: a manifest is downloaded data, never a path authority. A path
    that is absolute or holds a ``..`` segment is refused outright, and the resolved path must
    lie under ``base`` (a link cannot lead out)."""
    if not isinstance(rel, str) or not rel:
        raise ValueError(f'manifest {what} {rel!r} is not a relative path; refusing')
    parts = rel.replace('\\', '/').split('/')
    if PurePosixPath(rel).is_absolute() or PureWindowsPath(rel).is_absolute() or '..' in parts:
        raise ValueError(f'manifest {what} {rel!r} is absolute or leaves its directory; '
                         'refusing (a manifest is data, not a path authority)')
    root = Path(base).resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f'manifest {what} {rel!r} escapes {str(root)!r}; refusing '
                         '(a manifest is data, not a path authority)')
    return path


def _asset_root(local_dir: Path, asset_info: dict) -> Path:
    """Resolve the asset's directory STRICTLY INSIDE `local_dir`, or refuse.

    The manifest is DOWNLOADED DATA, and its `directory` reached every rmtree and
    join unvalidated. No `..` is needed for the
    escape: `Path(cache) / '/etc/x'` IS `Path('/etc/x')` -- absolute paths defeat
    any fix that only rejects traversal segments, so the rule is resolve-and-contain,
    never segment filtering. Every consumer of the asset's paths goes through here before
    touching the filesystem: the directory, and every path-bearing field under it (`files`,
    `entrypoint`, the keys of `sha256`), each through `_inside`.
    """
    root = _inside(Path(local_dir), asset_info.get('directory'), 'directory')
    for f in asset_info.get('files') or []:
        _inside(root, f, 'file name')
    if 'entrypoint' in asset_info:
        _inside(root, asset_info['entrypoint'], 'entrypoint')
    for name in (asset_info.get('sha256') or {}):
        _inside(root, name, 'sha256 file name')
    return root


def _entrypoint(local_dir: Path, asset_info: dict) -> Path:
    """The asset's entrypoint file, contained (`_inside`)."""
    return _inside(_asset_root(local_dir, asset_info), asset_info['entrypoint'], 'entrypoint')


def _digest_mismatches(local_dir: Path, asset_info: dict) -> list[tuple[Path, str, str]]:
    """The local files of the asset whose sha256 is not the one the manifest entry records, each
    as ``(path, recorded, actual)``. A file not present is no mismatch (completeness is
    :func:`_asset_files_present`'s job), and an entry without a `sha256` block (older manifests)
    records nothing to differ from."""
    import hashlib
    digests = asset_info.get('sha256')
    if not digests:
        return []
    base = _asset_root(local_dir, asset_info)
    mismatches = []
    for name, expected in digests.items():
        path = _inside(base, name, 'sha256 file name')
        if path.exists():
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                mismatches.append((path, expected, actual))
    return mismatches


def _verify_asset_digests(local_dir: Path, asset_info: dict) -> None:
    """Enforce the manifest's per-file `sha256` digests against the local copy.

    A cached file can change without any code change (a corrupted download, or an asset
    republished under the same name). With digests in the manifest, a corrupted or
    swapped cached file makes resolution raise ``RuntimeError`` rather than silently
    serve. Entries without a `sha256` block (older manifests) verify nothing, so old
    manifests keep working.
    """
    mismatches = _digest_mismatches(local_dir, asset_info)
    if mismatches:
        path, expected, actual = mismatches[0]
        raise RuntimeError(
            f"sha256 mismatch for cached asset file '{path}': expected {expected}, "
            f"got {actual}. The local copy does not match the manifest "
            f"(revision {asset_info.get('revision', '?')}); reinstall with "
            f"install_asset(..., force=True).")


def _refuse_another_copy(asset: str, revision: str, local_dir: Path, asset_info: dict,
                         repo_id: str | None, manifest_filename: str | None) -> None:
    """Raise ``RuntimeError`` where the cache holds files of ``asset`` that are not the ones the
    manifest at ``revision`` records (``asset_info``), naming both copies.

    The cache keeps one copy per asset name for every simplipy version that shares it, so the
    other copy is typically one a newer manifest published under the same name, installed by
    another version or by an install that read the current manifest. It is not served in place
    of the recorded one, and it is not replaced either: replacing it would take it from whatever
    installed it, which would replace it back.

    The remedies named fit the copy. One the cached current manifest records can be used by
    name, or set aside for the recorded one. One no cached manifest records (a corrupted or
    modified copy) fails every resolution's digest check, by name too, so only removing it or
    installing elsewhere is named."""
    mismatches = _digest_mismatches(local_dir, asset_info)
    if not mismatches:
        return
    current = _cached_manifest(repo_id=repo_id, manifest_filename=manifest_filename).get(asset)
    install_recorded = (f"pass another local_dir with install=True, or remove the installed copy "
                        f"(simplipy.uninstall('{asset}')) and resolve again with install=True")
    if (current and current.get('sha256') and current.get('directory') == asset_info.get('directory')
            and _asset_files_present(local_dir, current) and not _digest_mismatches(local_dir, current)):
        installed = (f"the one the last manifest fetched records (files at revision "
                     f"{current.get('revision')})")
        remedies = (f"To use the installed copy, resolve the asset by name alone "
                    f"(SimpliPyEngine.load(engine='{asset}')), which reads the current manifest. "
                    f"To install the recorded one, {install_recorded}.")
    else:
        installed = ("one no manifest copy in the local cache records (a corrupted or modified "
                     "copy, which a load by name refuses too)")
        remedies = f"To install the recorded one, {install_recorded}."
    files = '; '.join(f"{path.name}: sha256 {actual} installed, {expected} recorded"
                      for path, expected, actual in mismatches)
    raise RuntimeError(
        f"the installed copy of '{asset}' in {_asset_root(local_dir, asset_info)} is not the one "
        f"the asset manifest at revision {revision} records (files at revision "
        f"{asset_info.get('revision')}): {files}. The installed copy is {installed}; it is "
        f"neither served in place of the recorded one nor replaced. {remedies}")


def get_path(asset: str, install: bool = False, local_dir: Path | str | None = None, repo_id: str | None = None, manifest_filename: str | None = None, *, manifest_revision: str | None = None) -> str:
    """Resolve the local filesystem path to an asset's entrypoint file.

    This function serves as a universal resolver for SimpliPy assets. It first
    checks if the `asset` string is a valid local path. If not, it treats it
    as an official asset name.

    Resolution is offline first: an installed asset resolves from the local cache
    alone, through the manifest copy it was installed with, so loading it needs no
    network. The Hugging Face Hub is asked only when the asset is not installed or the
    cache holds no manifest copy; if the hub is unreachable then, the last cached
    manifest copy is used. Every resolution checks the cached files against the
    manifest's ``sha256`` digests, and a mismatch raises. Progress and failures are
    reported through :mod:`logging` (the ``simplipy.asset_manager`` logger), not
    printed.

    With ``manifest_revision``, the asset is the one the manifest at that revision records
    (how :meth:`SimpliPyEngine.load` resolves the default engine of a release that pins one,
    :data:`simplipy.DEFAULT_ENGINE_REVISION`): the manifest is read at that revision, from its
    cached copy when the cache holds one (a commit's manifest never changes) and from the hub
    otherwise, with no fallback to another revision's copy; the files are installed at the
    revision its entry records and checked against its digests. An installed copy whose files
    differ from them raises, naming both copies, and is not replaced.

    Parameters
    ----------
    asset : str
        The identifier for the asset. This can be a direct path to a local
        file (e.g., './my_rules.yaml') or the name of an official asset
        (e.g., 'acj-4-llm_0.15').
    install : bool, optional
        If True, automatically downloads and installs the asset from
        Hugging Face Hub if it is not found locally. Defaults to False.
    local_dir : pathlib.Path | str | None, optional
        The directory to check for the asset or install it into. If None,
        the default cache directory is used. Defaults to None.
    repo_id : str, optional
        The Hugging Face repository ID where the manifest is stored. If None, the default repository ID is used.
    manifest_filename : str, optional
        The filename of the manifest file. If None, the default filename is used.
    manifest_revision : str, optional, keyword-only
        A revision (a commit) of the manifest repository to resolve the asset by. If None (the
        default), the manifest's current state.

    Returns
    -------
    str
        The path to the asset's entrypoint file: a local path as given, or the entrypoint's
        path under ``local_dir`` (the default cache directory is absolute).

    Raises
    ------
    RuntimeError
        If the asset is not installed and no manifest can be fetched (no network and
        no cached copy), if the installation fails when `install=True`, or if a
        cached file does not match the manifest's ``sha256`` digest (reinstall with
        ``install_asset(..., force=True)``). With ``manifest_revision``: if the manifest at
        that revision is neither cached nor fetchable, if its entry records no digests, or if
        an installed copy differs from its entry.
    ValueError
        If `asset` is empty or not a string, or is not a local path and is not a known asset
        name in the manifest.
    FileNotFoundError
        If the asset is not found locally and `install` is False.

    """
    if not asset or not isinstance(asset, str):
        raise ValueError("Error: 'asset' must be a non-empty string.")

    # Check if 'asset' is a valid local path
    if Path(asset).exists():
        return asset

    if local_dir is None:
        local_dir = get_default_cache_dir()
    elif isinstance(local_dir, str):
        local_dir = Path(local_dir)

    if manifest_revision is not None:
        return _get_path_at_revision(asset, manifest_revision, install, local_dir, repo_id,
                                     manifest_filename)

    # An INSTALLED asset resolves from the local cache alone: the manifest copy it was
    # installed with names its files and digests, so no load needs the network. The hub is
    # asked only when the asset is not installed (or the cache holds no manifest).
    cached_info = _cached_manifest(repo_id=repo_id, manifest_filename=manifest_filename).get(asset)
    if cached_info and _asset_files_present(local_dir, cached_info):
        _verify_asset_digests(local_dir, cached_info)  # Raises on a corrupted cache
        return str(_entrypoint(local_dir, cached_info))

    # Otherwise, treat 'asset' as an official asset name
    manifest = fetch_manifest(repo_id=repo_id, manifest_filename=manifest_filename)
    if not manifest:
        raise RuntimeError("Could not fetch asset manifest.")

    asset_info = manifest.get(asset, {})
    if not asset_info:
        list_assets(asset_type='all')
        raise ValueError(f"Error: Unknown asset: '{asset}'. See above for available assets.")

    entrypoint_path = _entrypoint(local_dir, asset_info)

    if _asset_files_present(local_dir, asset_info):
        _verify_asset_digests(local_dir, asset_info)  # Raises on a corrupted cache
        return str(entrypoint_path)

    if install:
        _log.info("asset '%s' is not installed; installing", asset)
        if install_asset(asset, local_dir=local_dir, repo_id=repo_id, manifest_filename=manifest_filename):
            return str(entrypoint_path)
        else:
            raise RuntimeError(f"Failed to install asset '{asset}'.")

    raise FileNotFoundError(f"Asset '{asset}' is not installed. Use install=True to download it.")


def _get_path_at_revision(asset: str, revision: str, install: bool, local_dir: Path,
                          repo_id: str | None, manifest_filename: str | None) -> str:
    """:func:`get_path` for the manifest at ``revision`` (its ``manifest_revision``)."""
    # A commit's manifest never changes, so its cached copy is read first and the hub is asked
    # only for a copy the cache lacks. Another revision's copy is never read in its place.
    manifest = (_cached_manifest(repo_id=repo_id, manifest_filename=manifest_filename, revision=revision)
                or fetch_manifest(repo_id=repo_id, manifest_filename=manifest_filename, revision=revision))
    if not manifest:
        raise RuntimeError(f"Could not fetch the asset manifest at revision {revision}: the local "
                           "cache holds no copy of it, and the hub served none (its error is logged).")
    asset_info = manifest.get(asset)
    if not asset_info:
        raise ValueError(f"Error: the asset manifest at revision {revision} lists no asset '{asset}'.")
    if not asset_info.get('sha256'):
        raise RuntimeError(f"the asset manifest at revision {revision} records no sha256 digests for "
                           f"'{asset}', so its files cannot be told from another copy's; refusing")
    entrypoint_path = _entrypoint(local_dir, asset_info)
    _refuse_another_copy(asset, revision, local_dir, asset_info, repo_id, manifest_filename)
    if _asset_files_present(local_dir, asset_info):
        return str(entrypoint_path)
    if not install:
        raise FileNotFoundError(f"Asset '{asset}' (manifest revision {revision}) is not installed. "
                                "Use install=True to download it.")
    _log.info("asset '%s' (manifest revision %s) is not installed; installing", asset, revision)
    if not _install_entry(asset, asset_info, local_dir):
        raise RuntimeError(f"Failed to install asset '{asset}'.")
    # Another process may have installed another copy between the check above and the lock.
    _refuse_another_copy(asset, revision, local_dir, asset_info, repo_id, manifest_filename)
    return str(entrypoint_path)


def install_asset(asset: str, force: bool = False, local_dir: Path | str | None = None, repo_id: str | None = None, manifest_filename: str | None = None) -> bool:
    """Install a SimpliPy asset from Hugging Face Hub.

    Downloads all files associated with a given asset from its corresponding
    Hugging Face repository, pinned to the revision the manifest records, and
    places them in the specified local directory. Concurrent installs of the same
    asset are serialized by a file lock, so another process never sees a partial
    install. After the download, every file is checked against the manifest's
    ``sha256`` digests. Progress and failures are reported through :mod:`logging`
    (the ``simplipy.asset_manager`` logger), not printed.

    Parameters
    ----------
    asset : str
        The name of the official asset to install.
    force : bool, optional
        If True, any existing local version of the asset will be removed
        before the new version is installed. Defaults to False.
    local_dir : pathlib.Path | str | None, optional
        The directory to install the asset into. If None, the default cache
        directory is used. Defaults to None.
    repo_id : str, optional
        The Hugging Face repository ID where the manifest is stored. If None, the default repository ID is used.
    manifest_filename : str, optional
        The filename of the manifest file. If None, the default filename is used.

    Returns
    -------
    bool
        True if the installation was successful or if the asset was already
        installed. False if no manifest can be fetched, if the asset name is
        unknown, or on any download failure (HTTP, offline or connection errors
        alike); a failed download leaves no partial copy of the asset behind.

    Raises
    ------
    RuntimeError
        If a downloaded file does not match the manifest's ``sha256`` digest; the
        corrupt copy is removed.

    """
    manifest = fetch_manifest(repo_id=repo_id, manifest_filename=manifest_filename)
    if not manifest:
        return False

    asset_info = manifest.get(asset)
    if not asset_info:
        _log.error("unknown asset: '%s'", asset)
        list_assets(asset_type='all')
        return False

    if local_dir is None:
        local_dir = get_default_cache_dir()
    elif isinstance(local_dir, str):
        local_dir = Path(local_dir)
    return _install_entry(asset, asset_info, local_dir, force=force)


def _install_entry(asset: str, asset_info: dict, local_dir: Path, force: bool = False) -> bool:
    """Install the files the manifest entry ``asset_info`` records (:func:`install_asset`'s
    download, lock and digest check, for an entry already read)."""
    local_dir.mkdir(parents=True, exist_ok=True)
    local_path = _asset_root(local_dir, asset_info)

    # Serialize concurrent installs of the SAME asset across processes. Without this, multiple
    # workers racing on a cold cache observe a half-downloaded asset (the directory or entrypoint
    # exists before all files do) and load a corrupt engine. The lock makes install atomic w.r.t.
    # other processes; everyone else blocks, then finds a COMPLETE install.
    lock_path = str(local_dir / (asset_info['directory'].replace('/', '_') + '.lock'))
    with FileLock(lock_path):
        # Re-check INSIDE the lock: another process may have just completed the install.
        if _asset_files_present(local_dir, asset_info) and not force:
            _log.info("asset '%s' is already installed at %s; use force=True or --force to "
                      "reinstall", asset, local_path)
            return True

        if local_path.exists() and force:
            _log.info("force: removing the existing version of '%s'", asset)
            uninstall_asset(asset, quiet=True, local_dir=local_dir)
        elif local_path.exists():
            # A prior attempt left a PARTIAL install (dir present, files incomplete) -> clear it.
            shutil.rmtree(local_path, ignore_errors=True)

        _log.info("installing asset '%s' to %s", asset, local_path)
        from huggingface_hub import hf_hub_download
        try:
            for file in asset_info['files']:
                # Pin the download to the manifest's recorded revision when it
                # carries one -- "latest" is whatever the repo holds at that instant,
                # which is how the served ruleset changed under a running process.
                hf_hub_download(
                    repo_id=asset_info['repo_id'],
                    filename=f"{asset_info['directory']}/{file}",
                    repo_type="dataset",
                    local_dir=local_dir,
                    revision=asset_info.get('revision'),
                )
        except Exception as e:  # noqa: BLE001 -- the hub raises several families
            # Every download failure is the documented False, with its cause printed: the
            # hub raises HTTP, offline and connection errors from different families, and
            # catching only HfHubHTTPError let the others escape raw and leave a partial
            # download behind (the class `fetch_manifest` already handles this way).
            _log.error("error downloading asset '%s': %r", asset, e)
            # Clean up only THIS asset's partial download -- never the shared cache root
            # (rmtree(local_dir) would delete other assets / other workers' caches).
            if local_path.exists():
                shutil.rmtree(local_path, ignore_errors=True)
            return False
        # Verify what actually landed on disk against the manifest digests.
        # An integrity failure RAISES (distinct from the network-failure False):
        # a corrupt artifact must never be reported as installed.
        try:
            _verify_asset_digests(local_dir, asset_info)
        except RuntimeError:
            if local_path.exists():
                shutil.rmtree(local_path, ignore_errors=True)
            raise
        _log.info("installed '%s'", asset)
        return True


def uninstall_asset(asset: str, quiet: bool = False, local_dir: Path | str | None = None, repo_id: str | None = None, manifest_filename: str | None = None) -> bool:
    """Remove a locally installed SimpliPy asset.

    This function deletes the entire directory associated with the specified
    asset from the local filesystem.

    Parameters
    ----------
    asset : str
        The name of the asset to uninstall.
    quiet : bool, optional
        If True, logs nothing about the removal. Defaults to False.
    local_dir : pathlib.Path | str | None, optional
        The directory from which to uninstall the asset. If None, the
        default cache directory is used. Defaults to None.
    repo_id : str, optional
        The Hugging Face repository ID where the manifest is stored. If None, the default repository ID is used.
    manifest_filename : str, optional
        The filename of the manifest file. If None, the default filename is used.

    Returns
    -------
    bool
        True if the asset was successfully removed or was not installed to
        begin with. False if an OS error occurs during removal.

    Raises
    ------
    RuntimeError
        If no asset manifest can be fetched (no network and no cached copy): the directory to
        remove is not guessed.
    ValueError
        If `asset` is not a known asset name in the manifest.

    """
    if local_dir is None:
        local_dir = get_default_cache_dir()
    elif isinstance(local_dir, str):
        local_dir = Path(local_dir)

    manifest = fetch_manifest(repo_id=repo_id, manifest_filename=manifest_filename)
    if not manifest:
        # This used to GUESS `local_dir / asset` and return True having
        # deleted nothing -- a silent no-op sold as success on every manifest-fetch
        # failure. A deleter that cannot resolve what it is deleting must say so.
        raise RuntimeError(
            'could not fetch the asset manifest; refusing to guess which directory '
            f"to remove for {asset!r} (retry with network access)")
    asset_info = manifest.get(asset)
    if not asset_info:
        list_assets(asset_type='all', installed_only=True)
        raise ValueError(f"Error: Unknown asset: '{asset}'. See above for installed assets.")

    local_path = _asset_root(local_dir, asset_info)

    if not local_path.exists():
        if not quiet:
            _log.info("asset '%s' is not installed", asset)
        return True

    try:
        shutil.rmtree(local_path)
        if not quiet:
            _log.info("removed '%s'", asset)
        return True
    except OSError as e:
        if not quiet:
            _log.error("error removing '%s': %s", asset, e)
        return False


def list_assets(asset_type: AssetType, installed_only: bool = False, local_dir: Path | str | None = None, repo_id: str | None = None, manifest_filename: str | None = None) -> None:
    """List available or installed SimpliPy assets.

    Fetches the asset manifest and checks the local filesystem to print a
    formatted list of assets, their descriptions, and their installation
    status to standard output.

    Parameters
    ----------
    asset_type : {'engine', 'test-data', 'all'}
        The category of assets to list.
    installed_only : bool, optional
        If True, the list is filtered to show only assets that are currently
        installed locally. Defaults to False.
    local_dir : pathlib.Path | str | None, optional
        The directory to check for installed assets. If None, the default
        cache directory is used. Defaults to None.
    repo_id : str, optional
        The Hugging Face repository ID where the manifest is stored. If None, the default repository ID is used.
    manifest_filename : str, optional
        The filename of the manifest file. If None, the default filename is used.

    """
    manifest = fetch_manifest(repo_id=repo_id, manifest_filename=manifest_filename)
    if not manifest:
        return

    # Name the type in the header: `list --type all` prints one section per type,
    # and two identical "--- Installed Assets ---" banners read as a glitch.
    label = 'assets' if asset_type == 'all' else f'{asset_type} assets'
    print(f"--- {'Installed' if installed_only else 'Available'} {label} ---")

    if local_dir is None:
        local_dir = get_default_cache_dir()
    elif isinstance(local_dir, str):
        local_dir = Path(local_dir)

    found_any = False
    for name, info in manifest.items():
        if asset_type != 'all' and info.get('type') != asset_type:
            continue
        # COMPLETE install only (unifying with get_path): a bare directory-existence
        # test showed "[installed]" for partial downloads that get_path would refuse.
        is_installed = _asset_files_present(local_dir, info)

        if installed_only and not is_installed:
            continue

        status = "[installed]" if is_installed else ""
        print(f"- {name:<15} {status:<12} {info['description']}")
        found_any = True

    if not found_any:
        print(f"No {label} {'installed' if installed_only else 'available'}.")
