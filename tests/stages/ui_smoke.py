"""Drive the running web UI (app.py) through its API: staged tab end to end, then the normal mode.

Usage: python tests/stages/ui_smoke.py URL IMAGE [MESH.glb MESH_IMAGE]
  1. Staged: new job from IMAGE, background (birefnet), shape (trellis2_512), native texture  -> GLB
  2. Staged: new job from MESH_IMAGE, background, uploaded MESH, trellis2_mesh + photo reprojection (landmarks if
     installed) -> GLB
  3. Normal mode, 512 -> GLB
Prints one JSON line per step with the seconds and the result paths; exits 1 on the first failure.
"""
import json
import sys
import time

from gradio_client import Client, handle_file


def step(name, fn):
    t = time.time()
    try:
        out = fn()
    except Exception as e:
        print(json.dumps({"step": name, "ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
        sys.exit(1)
    print(json.dumps({"step": name, "ok": True, "seconds": round(time.time() - t, 1),
                      "out": str(out)[:400]}), flush=True)
    return out


def val(x):
    """A dropdown output comes back as its update dict: the selected value."""
    return x["value"] if isinstance(x, dict) and "value" in x else x


def req(x):
    """The first output (what the run works on); the client drops buttons, so it may come alone."""
    return x[0] if isinstance(x, (tuple, list)) else x


def main():
    url, image = sys.argv[1], sys.argv[2]
    mesh, mesh_image = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None)
    c = Client(url, verbose=False)
    print(c.view_api(return_format="str")[:3000], flush=True)
    # each stage is three calls, as in the page: start_* (what to work on) -> run_* (the work) -> finish_* (the result)
    c.predict(api_name="/new_job")
    start = step("start", lambda: c.predict(handle_file(image), api_name="/start_background"))
    step("background", lambda: c.predict(req(start), "birefnet", api_name="/run_background"))
    bg = c.predict(api_name="/finish_background")
    sh_req = req(c.predict(val(bg[0]), api_name="/start_shape"))
    step("shape", lambda: c.predict(sh_req, "trellis2_512", 42, False, 0, api_name="/run_shape"))
    sh = c.predict(api_name="/finish_shape")
    tx_req = req(c.predict(val(sh[0]), api_name="/start_texture"))
    step("texture_native", lambda: c.predict(tx_req, "trellis2", 42, 0, 1024, 200000, "auto", True, True, False,
                                             False, False, 1024, True, api_name="/run_texture"))
    step("texture_native_result", lambda: c.predict(api_name="/finish_texture")[1])
    if mesh:
        c.predict(api_name="/new_job")
        start_m = step("start_mesh", lambda: c.predict(handle_file(mesh_image), api_name="/start_background"))
        step("background_mesh", lambda: c.predict(req(start_m), "birefnet", api_name="/run_background"))
        c.predict(api_name="/finish_background")
        up = c.predict(handle_file(mesh_image), handle_file(mesh), api_name="/start_upload")
        step("upload_mesh", lambda: c.predict(req(up), handle_file(mesh), api_name="/upload_mesh"))
        shape = c.predict(api_name="/finish_upload")
        tx_req_m = req(c.predict(val(shape[0]), api_name="/start_texture"))
        step("texture_mesh_reproject", lambda: c.predict(tx_req_m, "trellis2_mesh", 42, 0, 2048, 200000, "auto", True,
                                                         True, False, True, True, 1024, True, api_name="/run_texture"))
        step("texture_mesh_result", lambda: c.predict(api_name="/finish_texture")[1])
    step("normal_512", lambda: c.predict(handle_file(image), "512", 42, False, 12, 1024, 200000, True, True, "gpu",
                                         "auto", False, api_name="/generate"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
