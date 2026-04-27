"""
Setup script for bug-fix-recommender dataset pipeline.
"""

from setuptools import setup, find_packages

setup(
    name="bug-fix-recommender",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "PyGithub==2.1.1",
        "gitpython==3.1.40",
        "pandas==2.1.4",
        "pyarrow==14.0.1",
        "PyYAML==6.0.1",
        "requests==2.31.0",
        "tenacity==8.2.3",
        "colorlog==6.8.0",
        "tqdm==4.66.1",
        "python-dotenv==1.0.0",
    ],
    python_requires=">=3.10",
)