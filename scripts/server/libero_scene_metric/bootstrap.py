"""Import the actual small upstream modules without eager policy registries."""
import sys
import types
from pathlib import Path

CODE = Path(__file__).resolve().parents[3]
for suffix in ('', '.model', '.dataloader', '.dataloader.transforms', '.dataloader.utils'):
    name = 'openwam' + suffix
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [str(CODE / 'third_party/OpenWAM/openwam' / suffix.strip('.').replace('.', '/'))]
        sys.modules[name] = module
sys.path.insert(0, str(CODE / 'scripts/server/libero_scene'))
sys.path.insert(0, str(CODE))
