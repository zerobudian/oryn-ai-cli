"""Read the operator's API credential without copying it into service metadata."""
import os
from pathlib import Path
import stat


def api_key(config):
    value = os.environ.get(config.api_key_env)
    if value:
        return value
    path = Path(config.state_dir) / 'api-key'
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077 or info.st_size > 4096):
                return None
            data = stream.read(4097)
        value = data.decode('utf-8').strip()
        if not value or any(ord(char) < 33 or ord(char) > 126 for char in value):
            return None
        return value
    except (OSError, UnicodeError):
        return None
