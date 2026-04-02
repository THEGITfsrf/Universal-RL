# setup.py
from setuptools import setup, find_packages

setup(
    name="universal",          # the name you'll use with pip
    version="0.1",
    packages=find_packages(),  # finds sub-packages automatically
    py_modules=["universal"],  # include your universal.py
)