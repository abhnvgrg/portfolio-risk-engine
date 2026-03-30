"""
Run All - Complete Pipeline
Execute the entire portfolio analysis pipeline
"""

import subprocess
import sys
import os

def run_script(script_name, description):
    """Run a Python script and display output"""
    print("\n" + "=" * 60)
    print(f"Running: {description}")
    print("=" * 60)
    
    result = subprocess.run(
        [sys.executable, f"src/{script_name}"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=False
    )
    
    if result.returncode == 0:
        print(f"\n[OK] {description} completed successfully")
    else:
        print(f"\n[FAIL] {description} failed with code {result.returncode}")
        return False
    
    return True

def main():
    """Run complete pipeline"""
    print("=" * 60)
    print("AI PORTFOLIO RISK SIMULATOR - FULL PIPELINE")
    print("=" * 60)
    
    scripts = [
        ("data_pipeline_mock.py", "Day 1: Data Pipeline"),
        ("portfolio_generator.py", "Day 2: Portfolio Generator"),
        ("risk_engine.py", "Day 3: Risk Engine"),
        ("portfolio_optimizer.py", "Day 4: Portfolio Optimizer"),
        ("scenario_simulator.py", "Day 5: Scenario Simulator"),
    ]
    
    for script, description in scripts:
        if not run_script(script, description):
            print("\n[ERROR] Pipeline stopped due to failure")
            return
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run Streamlit: streamlit run app.py")
    print("  2. Or run API: python src/api.py")
    print("  3. Or run tests: python test_suite.py")

if __name__ == "__main__":
    main()
