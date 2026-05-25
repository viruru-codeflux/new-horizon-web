"""DermAI — Production-grade skin disease classification system."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="dermai",
    version="0.1.0",
    author="DermAI Team",
    author_email="team@dermai.dev",
    description="Production-grade AI system for classifying 24+ skin diseases from images",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/dermai/dermai",
    project_urls={
        "Bug Tracker": "https://github.com/dermai/dermai/issues",
        "Documentation": "https://docs.dermai.dev",
    },
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "pytest-mock>=3.12.0",
            "ruff>=0.1.8",
            "black>=23.12.0",
            "mypy>=1.7.1",
            "pre-commit>=3.6.0",
        ],
        "notebook": [
            "jupyter>=1.0.0",
            "ipywidgets>=8.1.1",
            "jupyterlab>=4.0.9",
        ],
    },
    entry_points={
        "console_scripts": [
            "dermai-train=training.train:main",
            "dermai-evaluate=evaluation.evaluate:main",
            "dermai-serve=api.main:serve",
            "dermai-download=scripts.download_datasets:main",
            "dermai-inspect=scripts.inspect_datasets:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Healthcare Industry",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    license="MIT",
)
