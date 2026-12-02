"""Cross-platform launcher: replay by default; opt in to model inference."""
import argparse,os,sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(Path(__file__).with_name('config.local.json')))
    p.add_argument('--live',action='store_true');p.add_argument('--port',type=int,default=8781)
    p.add_argument('--no-browser',action='store_true')
    a=p.parse_args();e=os.environ.copy();e['QUERY_GUI_CONFIG']=str(Path(a.config).expanduser().resolve())
    e['QUERY_GUI_LIVE']='1' if a.live else '0';e['PYTHONDONTWRITEBYTECODE']='1'
    e['QUERY_GUI_NO_BROWSER']='1' if a.no_browser else '0'
    os.execve(sys.executable,[sys.executable,'-u',str(Path(__file__).with_name('server.py')),'--port',str(a.port)],e)
