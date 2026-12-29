import contextlib
import fcntl
import logging
import os
import shutil
import sys
import uuid
from pathlib import Path

import yaml


logger = logging.getLogger('Install')


class InstallError(Exception):
    """Error raised at installation."""


class DataNotFoundError(FileNotFoundError):
    """Data a calculator reads is missing from the directory the installer gives it; the message says how to install it."""


def download(url, target, size=None, max_retries=3, retry_wait=10):
    """
    Download file from input ``url``.

    Parameters
    ----------
    url : str, Path
        url to download file from.
    target : str, Path
        Path where to save the file, on disk.
    size : int, default=None
        Expected file size, in bytes, used to show progression bar.
        If not provided, taken from header (if the file is larger than a couple of GBs,
        it may be wrong due to integer overflow).
        If a sensible file size is obtained, a progression bar is printed.
    max_retries : int, default=3
        Number of attempts made when the server returns a transient (5xx) error,
        e.g. the Planck Legacy Archive occasionally answers with a plain-text
        "Internal Error. Please try later" body instead of the requested file.
    retry_wait : int, default=10
        Seconds to wait between retry attempts.
    """
    # Adapted from https://stackoverflow.com/questions/15644964/python-progress-bar-and-downloads
    logger.info(f'Downloading {url} to {target}.')
    import time
    import requests
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # See https://stackoverflow.com/questions/61991164/python-requests-missing-content-length-response
    if size is None:
        size = requests.head(url, headers={'Accept-Encoding': None}).headers.get('content-length')

    for attempt in range(1, max_retries + 1):
        response = requests.get(url, allow_redirects=True, stream=True)
        if response.status_code < 500 or attempt == max_retries:
            break
        logger.warning(f'Attempt {attempt:d}/{max_retries:d}: got HTTP {response.status_code:d} downloading {url}; retrying in {retry_wait:d}s.')
        time.sleep(retry_wait)

    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as exc:
        raise InstallError(f'Could not download {url} (HTTP {response.status_code:d}): {response.text[:200]}') from exc

    with open(target, 'wb') as file:
        if size is None or int(size) < 0:  # no content length header
            file.write(response.content)
        else:
            import shutil
            width = shutil.get_terminal_size((80, 20))[0] - 9  # pass fallback
            downloaded, size, current = 0, int(size), 0
            for data in response.iter_content(chunk_size=2048):
                downloaded += len(data)
                file.write(data)
                if size:
                    fraction = min(downloaded / size, 1.)
                    done = int(width * fraction)
                    if done > current:  # it seems, when content-length is not set iter_content does not care about chunk_size
                        print(f"\r[{'#' * done}{' ' * (width - done)}] [{fraction:3.0%}]", end='', flush=True)
                        current = done
            print()


def extract(in_fn, out_fn, remove=True):
    """
    Extract ``in_fn`` to ``out_fn``.

    Parameters
    ----------
    in_fn : str, Path
        Path to input, compressed, filename.
    out_fn : str, Path
        Path to output file / directory.
    remove : bool, default=True
        If ``True``, remove input file ``in_fn``.
    """
    in_fn, out_fn = Path(in_fn), Path(out_fn)
    is_tar = in_fn.suffixes[-2:-1] == ['.tar']
    if in_fn.suffix == '.gz' and not is_tar:
        import gzip
        with open(out_fn, 'wb') as out_file, gzip.open(in_fn, 'r') as gz_file:
            out_file.write(gz_file.read())
    elif in_fn.suffix == '.zip' and not is_tar:
        from zipfile import ZipFile
        with ZipFile(in_fn, 'r') as zip_file:
            zip_file.extractall(out_fn)
    else:
        import tarfile
        compression = in_fn.suffix[1:]
        if compression == 'tgz':
            compression = 'gz'
        with tarfile.open(in_fn, f'r:{compression}') as tar:
            tar.extractall(out_fn)
    if remove and out_fn != in_fn:
        in_fn.unlink()


@contextlib.contextmanager
def lock_directory(directory):
    """Context in which this process alone holds the lock of ``directory``: others wait for it. It locks nothing if the filesystem has no locks."""
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
        except OSError as exc:
            logger.warning(f'Could not lock {directory}: {exc!r}.')
        yield
    finally:
        os.close(descriptor)  # releases the lock


def write_text(fn, text):
    """Write ``text`` to file ``fn``, that is replaced in one step: another process reads the previous content or the new one, never a part of it. The file is left as it is if it has this content."""
    fn = Path(fn).resolve()  # a link to the file remains one
    if fn.is_file() and fn.read_text() == text:
        return
    new_fn = fn.with_name(f'.{fn.name}.{uuid.uuid4().hex}')
    try:
        new_fn.write_text(text)
        if fn.is_file():
            shutil.copymode(fn, new_fn)
        os.replace(new_fn, fn)
    finally:
        new_fn.unlink(missing_ok=True)


def exists_package(pkgname):
    """Check wether package with name ``pkgname`` can be imported."""
    try:
        pkg = __import__(pkgname)
    except ImportError:
        return False
    logger.info(f'Requirement already satisfied: {pkgname} in {Path(pkg.__file__).parent.parent}')
    del pkg
    return True


def exists_path(path):
    """Check whether this ``path`` exists on disk."""
    return Path(path).exists()


def pip(pkgindex, pkgname=None, install_dir=None, no_deps=False, force_reinstall=False, ignore_installed=False):
    """
    Install with PIP.

    Parameter
    ---------
    pkgindex : str
        Where to find the package.
        A package name (if registered on pypi), or a url, if on github;
        e.g. git+https://github.com/cosmodesi/desilike.
    pkgname : str, default=None
        Package name, to check whether the package is already installed.
        If ``None``, defaults to ``pkgindex``, or the end of ``pkgindex``,
        if 'https://' is found in it.
    install_dir : str, Path, default=None
        Installation directory. Defaults to PIP's default.
    no_deps : bool, default=False
        Does not install package's dependencies.
    force_reinstall : bool, default=False
        Force package's installation.
    ignore_installed : bool, default=False
        Ignore all (including e.g. package dependencies) previously installed packages.
    """
    if not force_reinstall:
        # Check if package already installed (to cope with git-provided package)
        if pkgname is None:
            if 'https://' in pkgindex:
                for part in pkgindex.split('#')[0].split('/')[::-1]:
                    pkgname = part
                    if pkgname:
                        break
            else:
                pkgname = pkgindex
        if exists_package(pkgname):
            return
    command = [sys.executable, '-m', 'pip', 'install', pkgindex, '--disable-pip-version-check']
    if install_dir is not None:
        command = [f'PYTHONUSERBASE={install_dir}'] + command + ['--user']
    if no_deps:
        command.append('--no-deps')
    if force_reinstall:
        command.append('--force-reinstall')
    if ignore_installed:
        command.append('--ignore-installed')
    command = ' '.join(command)
    logger.info(command)
    from subprocess import Popen, PIPE
    proc = Popen(command, universal_newlines=True, stdout=PIPE, stderr=PIPE, shell=True)
    out, err = proc.communicate()
    logger.info(out)
    if len(err):
        # Pass STDERR messages to the user, but do not
        # raise an error unless the return code was non-zero.
        if proc.returncode == 0:
            logger.warning(f'pip emitted messages on STDERR; these can probably be ignored:\n{err}')
        else:
            raise InstallError(f'potentially serious error detected during pip installation:\n{err}')


def source(fn):
    """Source input file ``fn`` and set associated environment variables.

    The ``PYTHONPATH`` the profile produces is the caller's own, plus what the profile adds. Only the entries not already on
    ``sys.path`` are put in front of it, in the profile's order: an entry already there keeps its place. Moving every entry to the
    front instead reordered the caller's environment -- with a profile prepending the interpreter's own site-packages, that directory
    jumped ahead of everything the environment had put before it, and a package imported after desilike resolved to whatever copy it
    held (measured: ``import camb`` gave the conda site-packages' CAMB 1.6.6 instead of the environment's CAMB 2.0.4).
    """
    import subprocess
    result = subprocess.run(['bash', '-c', f'source {fn} && env'], capture_output=True, text=True, check=False)
    for line in result.stdout.split('\n'):
        try:
            key, value = line.split('=')
            if key == 'PYTHONPATH':
                new_paths = [path for path in value.split(':') if path and path not in sys.path]
                for path in new_paths[::-1]:
                    # An entry the profile lists twice ends up once, at the front.
                    while path in sys.path:
                        sys.path.remove(path)
                    sys.path.insert(0, path)
            else:
                os.environ[key] = value
        except ValueError:
            pass


class Installer:
    """
    Installer. desilike's configuration ('config.yaml' and 'profile.sh') is saved
    under 'DESILIKE_CONFIG_DIR' environment variable if defined, else '~/.desilike'.

    Given some calculator one would like to install, the installer is typically used as:

    >>> installer = Installer(user=True)
    >>> installer(calculator)

    To install a profiler (e.g. :class:`MinuitProfiler`):

    >>> installer(MinuitProfiler)
    """
    home_dir = str(Path.home())

    def __init__(self, install_dir=None, user=False, no_deps=False, force_reinstall=False, ignore_installed=False, **kwargs):
        """
        Initialize installer.

        Parameters
        ----------
        install_dir : str, Path, default=None
            Installation directory. Defaults to directory in :attr:`config_fn` if provided,
            else 'DESILIKE_INSTALL_DIR' environment variable if defined, else PIP's default.
        user : bool, default=False
            If ``True``, installation directory is home directory.
        no_deps : bool, default=False
            Does not install package's dependencies.
        force_reinstall : bool, default=False
            Force package's installation.
        ignore_installed : bool, default=False
            Ignore all (including e.g. package dependencies) previously installed packages.
        """
        import site
        if user:
            if install_dir is not None:
                raise ValueError('Cannot provide both user and install_dir')
            install_dir = os.getenv('PYTHONUSERBASE', site.getuserbase())
        default_install_dir = os.getenv('DESILIKE_INSTALL_DIR', '')
        if not default_install_dir:
            default_install_dir = str(Path(site.getsitepackages()[0]).parents[2])
        # os.path.relpath: Path has no lexical equivalent (relative_to does not walk up before 3.12)
        lib_rel_install_dir = os.path.relpath(site.getsitepackages()[0], default_install_dir)
        if install_dir is not None:
            install_dir = str(install_dir)

        self.config_dir = os.getenv('DESILIKE_CONFIG_DIR', '')
        default_config_dir = str(Path(self.home_dir) / '.desilike')
        if not self.config_dir:
            self.config_dir = default_config_dir

        config_source = {}
        if Path(self.config_fn).is_file():
            config_source = self.config_fn
            if not all(os.access(path, os.W_OK) for path in [self.config_fn, self.config_dir]):  # from now on, write to home
                self.config_dir = default_config_dir
        config = self._load_config(config_source)

        if 'install_dir' not in config:
            config['install_dir'] = default_install_dir
            if install_dir is not None:
                config['install_dir'] = install_dir
            self.write({'install_dir': config['install_dir']})
        if install_dir is None:
            install_dir = config['install_dir']
        self.config = config
        self.install_dir = install_dir
        self.no_deps = bool(no_deps)
        self.force_reinstall = bool(force_reinstall)
        self.ignore_installed = bool(ignore_installed)
        install_dir_path = Path(self.install_dir)
        # os.path.normpath: collapses any '..' from lib_rel_install_dir lexically (Path keeps them)
        default = {'pylib_dir': os.path.normpath(install_dir_path / lib_rel_install_dir),
                   'bin_dir': str(install_dir_path / 'bin'),
                   'include_dir': str(install_dir_path / 'include'),
                   'dylib_dir': str(install_dir_path / 'lib')}
        for name, value in default.items():
            setattr(self, name, kwargs.pop(name, value))
        if kwargs:
            raise ValueError(f'Did not understand {kwargs}')

    @staticmethod
    def _load_config(source):
        """Load configuration from a dict or a .yaml file path; return a plain dict."""
        if isinstance(source, dict):
            return dict(source)
        if source and Path(source).is_file():
            with open(source) as file:
                return yaml.safe_load(file) or {}
        return {}

    @property
    def config_fn(self):
        """Path to .yaml configuration file."""
        return str(Path(self.config_dir) / 'config.yaml')

    @property
    def profile_fn(self):
        """Path to .sh profile to be sourced to set all paths."""
        return str(Path(self.config_dir) / 'profile.sh')

    def log_info(self, msg, *args, **kwargs):
        logger.info(msg, *args, **kwargs)

    def get(self, *args, **kwargs):
        """Get config option, e.g. ``install_dir``."""
        return self.config.get(*args, **kwargs)

    def __contains__(self, name):
        return name in self.config

    def __getitem__(self, name):
        """Get config option, e.g. ``install_dir``."""
        try:
            return self.config[name]
        except KeyError as exc:
            raise KeyError(f'Config option {name} does not exist in config {self.config_fn}; maybe the corresponding calculator should be installed?') from exc

    def __call__(self, obj):
        """
        Install input object ``obj``, which can be:

        - a calculator instance (all calculators in its dependency tree are installed)
        - a Profiler / Sampler class

        More generally, whatever exposes an :meth:`install` classmethod.
        """
        self.log_info(f'Installation directory is {self.install_dir}.')

        def install(cls):
            func = getattr(cls, 'install', None)
            if func is None:
                return
            func(self)
            self.setenv()

        from .base import Calculator, walk
        if isinstance(obj, Calculator):
            for calculator in walk(obj):
                install(type(calculator))
        else:
            install(obj if isinstance(obj, type) else type(obj))

    @property
    def reinstall(self):
        return self.force_reinstall or self.ignore_installed

    def pip(self, pkgindex, **kwargs):
        """
        Install Python package with PIP.

        Parameters
        ----------
        pkgindex : str
            Where to find the package.
            A package name (if registered on pypi), or a url, if on github;
            e.g. git+https://github.com/cosmodesi/desilike.

        **kwargs : dict
            Optionally, one can provide ``no_deps``, ``force_reinstall``, ``ignore_installed``
            to override :class:`Installer` attributes.
        """
        kwargs = {**dict(no_deps=self.no_deps, force_reinstall=self.force_reinstall, ignore_installed=self.ignore_installed), **kwargs}
        pip(pkgindex, install_dir=self.install_dir, **kwargs)
        self.write({name: getattr(self, name) for name in ['pylib_dir', 'bin_dir']})

    def data_dir(self, section=None, ro=False, files=None):
        """
        Return path to data directory, where one will typically save / install
        specific calculator data or code.

        Parameters
        ----------
        section : str, Calculator, type, default=None
            Section; typically this will be calculator's name. A calculator (or its class) stands for its ``installer_section``,
            and is named in the error raised when *files* are missing.
        ro : bool, default=False
            Read the data through the read-only alias declared by the ``'ro'`` configuration
            entry, if there is one. Pass this wherever data is *opened*, and leave it off
            wherever data is *written* -- an install must land on the canonical path.

            ``'ro'`` is a ``(from, to)`` prefix pair, or a list of them, and exists because the
            fastest path to read a file is often not the path it was installed at. On Perlmutter
            ``/global/cfs`` is projected to compute nodes through a read-write DVS mount, while
            ``/dvs_ro/cfs`` serves the same bytes over a caching read-only one; with every MPI
            rank independently reading the same 2.8 GB of ACT DR6 lensing data, that difference
            is the whole startup cost. Only some prefixes have a mirror -- ``/global/common``
            and ``/global/homes`` do not -- which is why this is a declared rule and not a
            blanket rewrite.
        files : list of str, default=None
            Files (or directories) that must exist in the data directory, relative to it, i.e. those about to be read. If one is missing,
            :class:`DataNotFoundError` is raised, saying how to install the data.

        Returns
        -------
        data_dir : str
            Path to data directory.
        """
        calculator = None
        if section is not None and not isinstance(section, str):
            calculator = section if isinstance(section, type) else type(section)
            section = calculator.installer_section
        base_dir = Path(self.install_dir) / 'data'
        if section is None:
            directory = str(base_dir)
        else:
            try:
                directory = self[section]['data_dir']
            except KeyError:
                directory = str(base_dir / section)
        if ro:
            rules = self.get('ro', None) or []
            # one (from, to) pair, or a list of them: `/global/cfs` has a read-only mirror and
            # `/global/common` does not, so a site generally needs more than one rule
            if rules and isinstance(rules[0], str):
                rules = [rules]
            for source, target in rules:
                if directory.startswith(source):
                    aliased = target + directory[len(source):]
                    # only when it is actually there: a rule that is wrong, or right only on one
                    # machine, then costs nothing instead of turning into a missing-file error
                    # somewhere far from the configuration that caused it -- which is what makes
                    # it safe to leave a site's `'ro'` set in a shared configuration
                    if os.path.exists(aliased):
                        directory = aliased
                    break
        missing = [file for file in (files or []) if not os.path.exists(os.path.join(directory, file))]
        if missing:
            name = calculator.__name__ if calculator is not None else section
            raise DataNotFoundError(f'{name} data not found in {directory} (missing {missing}). Install it with:\n'
                                    f'    from desilike.install import Installer\n    Installer()({name})\n'
                                    'or pass the location of the data to its constructor.')
        return directory

    def write(self, config, update=True):
        """
        Write configuration to :attr:`config_fn`, and the corresponding :attr:`profile_fn`. Several processes can do so at the same time.

        Parameters
        ----------
        config : dict
            Configuration.
        update : bool, default=True
            If ``True``, insert new 'pylib_dir', 'bin_dir', 'dylib_dir', 'source' entries
            on top of previous ones.
            If ``False``, such entries are overriden.
        """
        def make_list(value):
            # a list of the entries of value, or of value alone
            return list(value) if isinstance(value, (list, tuple, set, frozenset)) else [value]

        config = dict(config)
        dirs = ['pylib_dir', 'bin_dir', 'dylib_dir']
        for key in dirs + ['source']:
            if key in config:
                config[key] = make_list(config[key])
        Path(self.config_dir).mkdir(parents=True, exist_ok=True)
        with lock_directory(self.config_dir):  # from reading to writing, not to lose what another process adds in between
            if update and Path(self.config_fn).is_file():
                base_config = self._load_config(self.config_fn)
                config = {**base_config, **config}
                for key in dirs + ['source']:
                    paths = make_list(config.get(key, []))
                    config[key] = paths + [path for path in make_list(base_config.get(key, [])) if path not in paths]
            write_text(self.config_fn, yaml.safe_dump(config, default_flow_style=False, sort_keys=False))
            exports = [f"export {keybash}={':'.join(config[key] + [f'${keybash}'])}" for key, keybash in zip(dirs, ['PYTHONPATH', 'PATH', 'LD_LIBRARY_PATH']) if key in config]
            sources = [f'source {source_fn}' for source_fn in config.get('source', [])]
            write_text(self.profile_fn, '\n'.join(['#!/bin/bash', *exports, *sources]) + '\n')

    def setenv(self):
        """Set environment (i.e. set paths). Called in desilike's __init__.py."""
        if Path(self.profile_fn).is_file():
            source(self.profile_fn)
