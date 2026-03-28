from setuptools import find_packages, setup


setup(
    name="annulus-psych",
    version="0.1.0",
    description="Standalone packaging for the AnnulusPSYCH AI psychology toolkit.",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    include_package_data=True,
    install_requires=["numpy>=2.0.0"],
)
