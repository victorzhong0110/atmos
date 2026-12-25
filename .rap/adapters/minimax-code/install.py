"""Copy only to an explicitly selected local marketplace. No overwrite."""
import sys,shutil,base64
from pathlib import Path
dest=Path(sys.argv[1]).expanduser().resolve(strict=True)/'rap-advisor'
src=Path(__file__).resolve().parent/'rap-advisor'
shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__'))
(dest/'icon.png').write_bytes(base64.b64decode((dest/'icon.b64').read_text()))
print('Installed',dest,'; enable with mcode plugin enable rap-advisor@local')
