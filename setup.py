from setuptools import find_packages, setup  # Packaging helpers.

setup(
    name="mlflow-mlops-template",  # Package name.
    version="0.1.0",  # Version.
    packages=find_packages(),  # Automatically include src/* packages.
    install_requires=[],  # Keep empty; use requirements.txt in practice.
)
