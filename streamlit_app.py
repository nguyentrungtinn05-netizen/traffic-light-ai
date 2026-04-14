"""
Entry point cho Streamlit Community Cloud.
Streamlit Cloud yêu cầu file này ở root của repo.
"""
import runpy, sys, os

# Đảm bảo src/ nằm trong Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
os.chdir(os.path.dirname(__file__))

runpy.run_path(os.path.join(os.path.dirname(__file__), "src", "app.py"),
               run_name="__main__")
