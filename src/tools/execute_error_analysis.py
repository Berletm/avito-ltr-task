"""Execute the local analysis notebook and capture compact PNG figures."""
import contextlib
import io
import json
import os
import traceback
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/avito-matplotlib"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["MPLBACKEND"] = "Agg"

import nbformat
import matplotlib.pyplot as plt
import base64

path=Path("eda/blend_error_analysis.ipynb")
nb=nbformat.read(path,as_version=4)
env={"__name__":"__main__"}
current=[]
def show(*args,**kwargs):
    for num in plt.get_fignums():
        fig=plt.figure(num)
        output=io.BytesIO()
        fig.savefig(output,format="png",dpi=100,bbox_inches="tight")
        current.append(nbformat.v4.new_output("display_data",data={
            "image/png":base64.b64encode(output.getvalue()).decode("ascii"),
            "text/plain":"<matplotlib figure>",
        },metadata={}))
    plt.close("all")
plt.show=show
count=0
for i,cell in enumerate(nb.cells):
    if cell.cell_type!="code":continue
    print("Ячейка",i,flush=True)
    count+=1
    current=[]
    stream=io.StringIO()
    try:
        with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            exec(compile(cell.source,f"analysis_cell_{i}","exec"),env)
    except BaseException:
        print(stream.getvalue(),traceback.format_exc(),flush=True)
        cell.outputs=[nbformat.v4.new_output("stream",name="stderr",text=stream.getvalue()+traceback.format_exc())]
        nbformat.write(nb,path)
        raise
    out=stream.getvalue()
    if out:current.insert(0,nbformat.v4.new_output("stream",name="stdout",text=out))
    cell.outputs=current
    cell.execution_count=count
    print(out,flush=True)
    nbformat.write(nb,path)

# Keep the tabular group-level diagnostics in the isolated artifact directory.
for name,g in env["runs"].items():
    g.to_csv(f"eda/blend_error_analysis/{name}_per_search.csv")
print("Готово",flush=True)
