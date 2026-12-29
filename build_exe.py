"""Build the Windows executable: python build_exe.py

Needs the packages of requirements-dev.txt. The result is
dist/ThermoProcessCalc_v2.5.exe (one file, no console window, no Python
needed on the target PC). The GitHub Actions workflow runs this script.
"""

import subprocess
import sys

PROGRAM = "ThermoProcessCalc_v2.5.py"
EXE_NAME = "ThermoProcessCalc_v2.5"

command = [
    sys.executable, "-m", "PyInstaller",
    "--noconfirm", "--clean",
    "--onefile", "--windowed",
    "--name", EXE_NAME,
    "--icon", "assets/icon.ico",
    # PYroMat reads its gas data files at run time: collect all of them
    "--collect-all", "pyromat",
    PROGRAM,
]

print("Running:", " ".join(command))
subprocess.check_call(command)
print(f"Done. The executable is dist/{EXE_NAME}.exe")
