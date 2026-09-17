import sys

from setuptools import Extension, setup


setup(ext_modules=[Extension(
    'slippi_ai._controller_nerfs',
    sources=['slippi_ai/_controller_nerfs.c'],
    extra_compile_args=(['/O2', '/fp:strict'] if sys.platform == 'win32'
                        else ['-O3', '-std=c11', '-ffp-contract=off']),
    libraries=[] if sys.platform == 'win32' else ['m'],
)])
