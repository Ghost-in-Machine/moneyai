# Shipit OS generated buildozer.spec
# Edit title / package.name / requirements as needed, then re-run shipit.

[app]

# (str) Title of your application
title = Moneyai

# (str) Package name
package.name = moneyai

# (str) Package domain (needed for android/ios packaging)
package.domain = org.shipit

# (str) Source code where main.py lives
source.dir = .

# (list) Source files to include
source.include_exts = py,png,jpg,jpeg,kv,atlas,ttf,txt,json,yaml,html,js,css,mp3,wav,ogg,gif,xml

# (list) Source files to exclude
source.exclude_exts = spec,pyc,pyo

# (list) List of directory to exclude
source.exclude_dirs = tests, bin, venv, .venv, .git, .github, dist, build, __pycache__

# (str) Application versioning
version = 0.1.0

# (list) Application requirements (comma separated)
requirements = python3==3.11.5,hostpython3==3.11.5,kivy,numpy,pandas,pyyaml,tzdata

# (str) Supported orientation
orientation = portrait

# (bool) Indicate if the application should be fullscreen or not
fullscreen = 0

#------------------------------------------------------------------------------
# Android specific
#------------------------------------------------------------------------------

android.api = 34
android.minapi = 24
android.ndk = 25b
android.accept_sdk_license = True
android.build_tools_version = 34.0.0
android.archs = arm64-v8a, armeabi-v7a
android.logcat_filters = *:S python:D

# Android entrypoint: main.py (safe synthetic-backtest demo)

#------------------------------------------------------------------------------
# Buildozer settings
#------------------------------------------------------------------------------

[buildozer]

log_level = 2
warn_on_root = 0
