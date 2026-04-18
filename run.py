import sys, os

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
os.environ["PYTHONPATH"] = project_root

import uvicorn, webbrowser, threading, time

def open_browser():
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:8000/app")

if __name__ == "__main__":
    threading.Thread(target=open_browser, daemon=True).start()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
