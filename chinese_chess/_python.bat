@echo off
rem Locate a usable Python interpreter and store it in PYEXE.
rem Other launchers do:  call "%~dp0_python.bat"   then   "%PYEXE%" xxx.py
rem
rem Why this file exists: the launchers used to call plain "python", which only
rem works if Python is on PATH. After Python was reinstalled (2026-10-15) the
rem PATH entry disappeared, so every launcher died with
rem    'python' is not recognized as an internal or external command
rem This helper finds the interpreter wherever it actually is.
rem
rem Pure ASCII on purpose: a .bat containing non-ASCII bytes makes cmd.exe
rem mis-parse its own file (it swallows the first letter of later commands).

set "PYEXE="

rem 1) explicit override, so you can force one:  set CHESS_PY=C:\path\python.exe
if defined CHESS_PY if exist "%CHESS_PY%" set "PYEXE=%CHESS_PY%"
if defined PYEXE goto done

rem 2) standalone per-user Python, e.g. ...\Python\pythoncore-3.14-64\python.exe
for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-*") do (
    if not defined PYEXE if exist "%%~fD\python.exe" set "PYEXE=%%~fD\python.exe"
)
if defined PYEXE goto done

rem 3) classic per-user install, e.g. ...\Programs\Python\Python313\python.exe
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python*") do (
    if not defined PYEXE if exist "%%~fD\python.exe" set "PYEXE=%%~fD\python.exe"
)
if defined PYEXE goto done

rem 4) all-users install
for /d %%D in ("%ProgramFiles%\Python*") do (
    if not defined PYEXE if exist "%%~fD\python.exe" set "PYEXE=%%~fD\python.exe"
)
if defined PYEXE goto done

rem 5) whatever is on PATH (last resort: Windows ships a fake python.exe stub
rem    in WindowsApps that just opens the Store, so prefer the checks above)
for /f "delims=" %%I in ('where python.exe 2^>nul') do (
    if not defined PYEXE set "PYEXE=%%I"
)
if defined PYEXE goto done

rem 6) the py launcher
for /f "delims=" %%I in ('where py.exe 2^>nul') do (
    if not defined PYEXE set "PYEXE=%%I"
)

:done
exit /b
