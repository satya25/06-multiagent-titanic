"""
===============================================================================
Environment Check Script
===============================================================================

File: check_environment.py
Location: project root

Purpose:
--------
This script verifies that all required Python libraries for the Titanic
multi-agent pipeline are installed in the development environment. It attempts
to import each library and prints its version if available. If a library is
missing, the script reports it clearly.

Key Features:
-------------
1. Annotated file header for clarity.
2. Verbose docstrings explaining purpose and usage.
3. Strict PEP 8 compliance for readability and maintainability.
4. Includes all mandatory libraries:
   - pandas
   - numpy
   - scikit-learn
   - streamlit
   - plotly
   - requests
   - xarray (dependency for Plotly Express)
   - matplotlib (used in earlier agents)
   - seaborn (optional, but included for completeness)

Usage:
------
Run directly from the command line:
    python check_environment.py

Author:
-------
Satya Prakash Nigam (Project Lead)
===============================================================================
"""

import importlib


def check_libraries() -> None:
    """
    Checks the installation status and version of required libraries.

    Iterates through a dictionary of required libraries, attempts to import
    each one, and prints whether it is installed along with its version.
    If a library is not installed, prints a clear message.

    Returns
    -------
    None
    """
    required_libs = {
        "pandas": "pandas",
        "numpy": "numpy",
        "scikit-learn": "sklearn",
        "streamlit": "streamlit",
        "plotly": "plotly",
        "requests": "requests",
        "xarray": "xarray",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
    }

    print("🔍 Checking development environment...\n")

    for lib_name, import_name in required_libs.items():
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "Version info not available")
            print(f"{lib_name}: ✅ Installed (version {version})")
        except ImportError:
            print(f"{lib_name}: ❌ Not installed")

    print("\nEnvironment check complete.")


def main() -> None:
    """
    Main entry point for the environment check script.

    Calls the check_libraries function to perform the environment validation.

    Returns
    -------
    None
    """
    check_libraries()


if __name__ == "__main__":
    main()
