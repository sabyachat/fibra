"""
fibra.gui.cosrem_gui
-----------------------
Cosmic-ray rejection GUI -- a faithful port of the Tier-0 ``IFUCosmicCleanerApp``
tkinter application in ``cosrem.py``: a left control column (method radio,
Option-1 single-frame parameters, Option-2 temporal parameters, output filename,
Execute) and a right matplotlib canvas with a navigation toolbar. It drives the
fibra cores :func:`fibra.core.cosrem.clean_lacosmic` and ``clean_temporal``
(verified bit-identical to the originals) through fibra containers, and on
Execute it also writes the tuned parameters back into the config (fibra's
"tune once -> run headless" contract).
"""

from __future__ import annotations

import os
import numpy as np

from ..containers import Image2D
from ..config import ReductionConfig
from ..core import cosrem as ccr
from ..instrument import get_spectrograph
from .base import InteractiveStage, stage_title


class CosremTuner(InteractiveStage):
    section = "cosrem"

    def __init__(self, config: ReductionConfig, image: Image2D = None,
                 frame_path: str = "", ext: int = 0):
        super().__init__(config)
        self.spec = get_spectrograph(config.instrument)
        self.ext = int(ext)
        self.raw_image = image                 # preloaded single frame (Option 1)
        self.raw_path = frame_path
        self.frames = []                       # list[Image2D] for temporal (Option 2)
        self.frame_paths = []
        self.cleaned = None

    # -- launch (tkinter mainloop, not matplotlib) ----------------------
    def run(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.build()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        """Commit the current parameters (so the main GUI picks them up) and close."""
        try:
            self.commit(save=True)
        except Exception:
            pass
        self.root.destroy()

    def build(self):
        tk, ttk = self.tk, self.ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        p = self.config.cosrem
        self.root.title(stage_title("cosrem"))
        self.root.geometry("1100x800")

        main_frame = ttk.Frame(self.root); main_frame.pack(fill=tk.BOTH, expand=True)
        control_frame = ttk.Frame(main_frame, width=400)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        plot_frame = ttk.Frame(main_frame)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # --- METHOD SELECTION ---
        selection_frame = ttk.LabelFrame(control_frame, text="Rejection Methodology")
        selection_frame.pack(fill=tk.X, pady=5, ipadx=5, ipady=5)
        init_method = "temporal" if p.method == "temporal" else "analytical"
        self.method_var = tk.StringVar(value=init_method)
        ttk.Radiobutton(selection_frame, text="Option 1: Analytical IFU (PyCosmic Proxy)",
                        variable=self.method_var, value="analytical",
                        command=self.toggle_method_states).pack(anchor="w", pady=2)
        ttk.Radiobutton(selection_frame, text="Option 2: Temporal / Dither Stacking",
                        variable=self.method_var, value="temporal",
                        command=self.toggle_method_states).pack(anchor="w", pady=2)

        # --- OPTION 1: ANALYTICAL (SINGLE FRAME) ---
        self.frame_analytical = ttk.LabelFrame(control_frame, text="Option 1 Parameters (Single Frame)")
        self.frame_analytical.pack(fill=tk.X, pady=5, ipadx=5, ipady=5)
        self.file_single_var = tk.StringVar(
            value=os.path.basename(self.raw_path) if self.raw_path else "No file selected")
        ttk.Button(self.frame_analytical, text="Load Single FITS",
                   command=self.load_single_fits).pack(fill=tk.X, pady=2)
        ttk.Label(self.frame_analytical, textvariable=self.file_single_var,
                  wraplength=350).pack(anchor="w")
        self.var_sigclip = tk.DoubleVar(value=float(p.sigclip))
        self.create_slider(self.frame_analytical, "Detection Threshold (sigclip):", 2.0, 15.0, self.var_sigclip)
        self.var_fiber_width = tk.IntVar(value=int(p.fiber_width))
        self.create_slider(self.frame_analytical, "Fiber Trace Width (pixels):", 1, 20, self.var_fiber_width, res=1)
        self.var_contrast = tk.DoubleVar(value=float(p.contrast))
        self.create_slider(self.frame_analytical, "Edge Contrast Limit:", 1.0, 10.0, self.var_contrast)
        self.var_grow = tk.IntVar(value=int(p.grow))
        self.create_slider(self.frame_analytical, "Mask Grow (dilation iters):", 0, 5, self.var_grow, res=1)

        # --- OPTION 2: TEMPORAL (MULTI FRAME) ---
        self.frame_temporal = ttk.LabelFrame(control_frame, text="Option 2 Parameters (Multiple Frames)")
        self.frame_temporal.pack(fill=tk.X, pady=5, ipadx=5, ipady=5)
        self.file_multi_var = tk.StringVar(value="No files selected")
        ttk.Button(self.frame_temporal, text="Load Multiple FITS Files",
                   command=self.load_multi_fits).pack(fill=tk.X, pady=2)
        ttk.Label(self.frame_temporal, textvariable=self.file_multi_var,
                  wraplength=350).pack(anchor="w")
        self.var_sigma_high = tk.DoubleVar(value=float(p.sigma_high))
        self.create_slider(self.frame_temporal, "Upper Sigma Clip (reject CRs):", 1.0, 10.0, self.var_sigma_high)

        # --- OUTPUT & EXECUTION ---
        exec_frame = ttk.Frame(control_frame); exec_frame.pack(fill=tk.X, pady=20)
        default_out = (os.path.splitext(self.raw_path)[0] + "_cr.fits") if self.raw_path else "cleaned_ifu.fits"
        self.out_file_var = tk.StringVar(value=default_out)
        ttk.Label(exec_frame, text="Output Filename (Option 1 Only):").pack(anchor="w")
        self.out_file_entry = ttk.Entry(exec_frame, textvariable=self.out_file_var)
        self.out_file_entry.pack(fill=tk.X, pady=2)
        self.process_btn = ttk.Button(exec_frame, text="Execute Cosmic Ray Rejection",
                                      command=self.process_data)
        self.process_btn.pack(fill=tk.X, pady=10)
        ttk.Button(exec_frame, text="Close", command=self._on_close).pack(fill=tk.X, pady=2)

        # --- PLOTTING CANVAS ---
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Data Preview"); self.ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=self.tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, plot_frame).update()

        if self.raw_image is not None:
            self.plot_image(self.raw_image.data, "Raw IFU Data (Single Frame)")
        self.toggle_method_states()

    # -- helpers ---------------------------------------------------------
    def create_slider(self, parent, label, vmin, vmax, var, res=0.1):
        tk, ttk = self.tk, self.ttk
        ttk.Label(parent, text=label).pack(anchor="w", pady=(5, 0))
        tk.Scale(parent, from_=vmin, to=vmax, resolution=res,
                 orient=tk.HORIZONTAL, variable=var).pack(fill=tk.X)

    def set_widget_state(self, widget, state):
        try:
            widget.configure(state=state)
        except self.tk.TclError:
            pass
        for child in widget.winfo_children():
            self.set_widget_state(child, state)

    def toggle_method_states(self):
        if self.method_var.get() == "analytical":
            self.set_widget_state(self.frame_analytical, "normal")
            self.set_widget_state(self.frame_temporal, "disabled")
            self.out_file_entry.configure(state="normal")
        else:
            self.set_widget_state(self.frame_analytical, "disabled")
            self.set_widget_state(self.frame_temporal, "normal")
            self.out_file_entry.configure(state="disabled")

    def load_single_fits(self):
        from tkinter import filedialog, messagebox
        path = filedialog.askopenfilename(filetypes=[("FITS files", "*.fits")])
        if not path:
            return
        try:
            self.raw_image = Image2D.read(path, ext=self.ext)
            self.raw_path = path
            self.file_single_var.set(os.path.basename(path))
            self.plot_image(self.raw_image.data, "Raw IFU Data (Single Frame)")
        except Exception as e:
            messagebox.showerror("Ingestion Error", f"Failed to load single FITS:\n{e}")

    def load_multi_fits(self):
        from tkinter import filedialog, messagebox
        paths = filedialog.askopenfilenames(filetypes=[("FITS files", "*.fits")])
        if not paths:
            return
        if len(paths) < 3:
            messagebox.showwarning("Temporal Stacking", "Temporal median-clipping "
                                   "mathematically requires at least 3 distinct exposures "
                                   "to establish variance.")
            return
        try:
            imgs = [Image2D.read(p, ext=self.ext) for p in paths]
            shapes = {im.data.shape for im in imgs}
            if len(shapes) > 1:
                raise ValueError("All input frames must have identical pixel dimensions.")
            self.frames = imgs; self.frame_paths = list(paths)
            self.file_multi_var.set(f"{len(paths)} frames successfully loaded.")
            preview = np.nanmedian(np.stack([im.data for im in imgs], 0), axis=0)
            self.plot_image(preview, "Raw Median Stack Preview")
        except Exception as e:
            messagebox.showerror("Ingestion Error", f"Failed to load multiple FITS:\n{e}")

    def plot_image(self, data, title):
        self.ax.clear()
        finite = data[np.isfinite(data)]
        vmin, vmax = np.percentile(finite, [5, 95]) if finite.size else (0, 1)
        self.ax.imshow(data, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        self.ax.set_title(title); self.ax.axis("off")
        self.canvas.draw()

    def process_data(self):
        from tkinter import messagebox
        method = self.method_var.get()
        self.process_btn.config(state=self.tk.DISABLED)
        self.root.update_idletasks()
        try:
            if method == "analytical":
                if self.raw_image is None:
                    raise ValueError("No single FITS file loaded for Option 1 processing.")
                from ..core.detproc import frame_gain
                out = ccr.clean_lacosmic(self.raw_image, gain=frame_gain(self.raw_image, self.spec.gain),
                                         read_noise=self.spec.read_noise,
                                         sigclip=self.var_sigclip.get(),
                                         fiber_width=int(self.var_fiber_width.get()),
                                         contrast=self.var_contrast.get(),
                                         grow=int(self.var_grow.get()))
                self.cleaned = out
                out_path = self.out_file_var.get()
                out.write(out_path)
                self.plot_image(out.data, f"Cleaned (Option 1: sigclip={self.var_sigclip.get():.1f})")
                self.commit(save=True)             # write tuned params to config
                messagebox.showinfo("Success", f"Cleaned single frame written to:\n{out_path}")
            else:
                if len(self.frames) < 3:
                    raise ValueError("Insufficient FITS files loaded for Option 2 processing.")
                from ..core.detproc import frame_gain
                cleaned = ccr.clean_temporal(self.frames, gain=frame_gain(self.frames[0], self.spec.gain),
                                             read_noise=self.spec.read_noise,
                                             sigma_high=self.var_sigma_high.get())
                for src, cimg in zip(self.frame_paths, cleaned):
                    base, ext = os.path.splitext(src)
                    cimg.write(f"{base}_cr.fits" if ext.lower() == ".fits" else f"{src}_cr.fits")
                self.plot_image(cleaned[0].data, f"Cleaned Preview (Frame 1 of {len(cleaned)})")
                self.commit(save=True)
                messagebox.showinfo("Success", f"Successfully cleaned {len(self.frames)} frames.\n"
                                    f"Saved with '_cr.fits' suffixes.")
        except Exception as e:
            messagebox.showerror("Processing Failure", str(e))
        finally:
            self.process_btn.config(state=self.tk.NORMAL)

    # -- config write-back ----------------------------------------------
    def collect(self):
        method = "lacosmic" if self.method_var.get() == "analytical" else "temporal"
        return {"method": method,
                "sigclip": float(self.var_sigclip.get()),
                "fiber_width": int(self.var_fiber_width.get()),
                "contrast": float(self.var_contrast.get()),
                "grow": int(self.var_grow.get()),
                "sigma_high": float(self.var_sigma_high.get())}


def launch(config: ReductionConfig, frame_path: str, ext: int = 0):
    img = None
    if frame_path and os.path.exists(frame_path):
        try:
            img = Image2D.read(frame_path, ext=ext)
        except Exception:
            img = None
    CosremTuner(config, image=img, frame_path=frame_path or "", ext=ext).run()
