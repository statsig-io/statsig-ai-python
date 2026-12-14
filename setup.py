import os

from setuptools import setup, find_packages

with open(
    os.path.join(os.path.abspath(os.path.dirname(__file__)), "statsig_ai", "version.py"),
    encoding="utf-8",
) as f:
    exec(f.read())

with open(
    os.path.join(os.path.abspath(os.path.dirname(__file__)), "README.md"),
    encoding="utf-8",
) as r:
    README = r.read()

# pyproject.toml declares the name, Python version and dependencies.
setup(
    name="statsig_ai",
    # pylint: disable=undefined-variable
    version=__version__,  # type: ignore
    description="Statsig AI Python SDK",
    long_description=README,
    long_description_content_type="text/markdown",
    author="",
    author_email="",
    url="https://github.com/statsig-io/statsig-ai-python",
    license="ISC",
    classifiers=[
        "Intended Audience :: Developers",
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    include_package_data=True,
    # Ship the vendored packages' licenses and notes with their code.
    package_data={"statsig_ai._vendor.combustache": ["LICENSE", "README.md"]},
    packages=find_packages(include=["statsig_ai", "statsig_ai.*"]),
)
