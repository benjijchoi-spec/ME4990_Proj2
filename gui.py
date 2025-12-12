import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import os

from models import load_all_models, predict, preprocess_image

# ------------------------------------------------
# Load models
# ------------------------------------------------
modelA, modelB, modelC = load_all_models()
models_dict = {
    "Method 1": modelA,
    "Method 2": modelB,
    "Method 3": modelC
}

BRAIN_COLORS = {
    "Method 1": "red",
    "Method 2": "green",
    "Method 3": "blue"
}

# ------------------------------------------------
# Gather images
# ------------------------------------------------
def gather_images_from_folder(folder_path, limit=None):
    images = []
    for root, dirs, files in os.walk(folder_path):
        for f in sorted(files):
            if not f.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            parent = os.path.basename(root)
            label = None
            if len(parent) == 1 and parent.isdigit():
                label = int(parent)
            else:
                if f and f[0].isdigit():
                    label = int(f[0])
            if label is None:
                continue

            images.append((os.path.join(root, f), label))
            if limit and len(images) >= limit:
                return images
    return images


# ------------------------------------------------
# Main GUI Class
# ------------------------------------------------
class MNISTRaceGUI:
    def __init__(self, master):
        self.master = master
        master.title("Number Image Recognition Program")
        master.geometry("1200x800")
        master.resizable(False, False)

        self.images = []
        self.image_index = 0
        self.predicted_flags = []

        # Draw gradient on root window
        self.create_gradient_background()

        # Show the first page
        self.show_title_screen()

    # ------------------------------------------------
    # UNIVERSAL GRADIENT BACKGROUND (entire window)
    # ------------------------------------------------
    def create_gradient_background(self):
        self.bg_canvas = tk.Canvas(self.master, width=1200, height=800,
                                   highlightthickness=0, bd=0)
        self.bg_canvas.place(x=0, y=0, relwidth=1, relheight=1)

        for i in range(800):
            r = int(225 - i * 0.05)
            g = int(235 - i * 0.05)
            b = 255
            color = f"#{r:02x}{g:02x}{b:02x}"
            self.bg_canvas.create_line(0, i, 1200, i, fill=color)

    # ------------------------------------------------
    # TITLE SCREEN
    # ------------------------------------------------
    def show_title_screen(self):
        for widget in self.master.winfo_children():
            if widget is not self.bg_canvas:
                widget.destroy()

        # Center glass panel
        panel_width = 750
        panel_height = 400

        panel = tk.Frame(
            self.master,
            bg="#ffffff",
            highlightbackground="#d0d0d0",
            highlightthickness=2
        )
        panel.place(relx=0.5, rely=0.5, anchor="center",
                    width=panel_width, height=panel_height)

        # Two-line title (to avoid clipping)
        title_line1 = tk.Label(
            panel,
            text="Number Image Recognition",
            font=("Segoe UI", 32, "bold"),
            fg="#222",
            bg="#ffffff"
        )
        title_line1.pack(pady=(45, 0))

        title_line2 = tk.Label(
            panel,
            text="Program",
            font=("Segoe UI", 32, "bold"),
            fg="#222",
            bg="#ffffff"
        )
        title_line2.pack(pady=(0, 20))

        subtitle = tk.Label(
            panel,
            text="Select a test set folder to begin",
            font=("Segoe UI", 20),
            fg="#555",
            bg="#ffffff"
        )
        subtitle.pack(pady=(0, 35))

        # Fancy gradient-style button
        btn = tk.Button(
            panel,
            text="Choose Test Folder",
            font=("Segoe UI", 20, "bold"),
            bg="#4e8cff",
            fg="white",
            activebackground="#6ea0ff",
            activeforeground="white",
            relief="flat",
            cursor="hand2",
            command=self.handle_initial_folder_selection
        )
        btn.pack()

        # Button hover animation
        def on_enter(e):
            btn.config(bg="#6ea0ff", font=("Segoe UI", 21, "bold"))
        def on_leave(e):
            btn.config(bg="#4e8cff", font=("Segoe UI", 20, "bold"))
        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    # ------------------------------------------------
    # Select folder from title page
    # ------------------------------------------------
    def handle_initial_folder_selection(self):
        folder = filedialog.askdirectory(
            title="Select testing folder (contains 0..9 subfolders)"
        )
        if not folder:
            return

        imgs = gather_images_from_folder(folder, limit=10)
        if not imgs:
            messagebox.showerror("Error", "No valid labeled images found.")
            return

        self.images = imgs
        self.image_index = 0
        self.predicted_flags = [False] * len(self.images)

        # Build main interface and show first image
        self.build_main_screen()
        self.show_image()

    # ------------------------------------------------
    # MAIN SCREEN (over gradient)
    # ------------------------------------------------
    def build_main_screen(self):
        for widget in self.master.winfo_children():
            if widget is not self.bg_canvas:
                widget.destroy()

        center_frame = tk.Frame(self.master, bg="", highlightthickness=0)
        center_frame.pack(expand=True)

        # White canvas stays white
        self.canvas_w, self.canvas_h = 600, 500
        self.canvas = tk.Canvas(center_frame, width=self.canvas_w, height=self.canvas_h,
                                bg="white", highlightthickness=1,
                                highlightbackground="#ccc")
        self.canvas.pack(pady=(20, 10))

        self.img_x = self.canvas_w // 2
        self.img_y = 180
        self.brain_y = 380
        self.brain_xs = [170, self.canvas_w // 2, self.canvas_w - 170]

        self.image_label_text = self.canvas.create_text(
            self.img_x, self.img_y - 120,
            text="",
            font=("Arial", 20, "bold")
        )

        # Load brain icons
        base = os.path.dirname(os.path.abspath(__file__))
        self.brain_photo = {}
        for i, key in enumerate(["Method 1", "Method 2", "Method 3"], start=1):
            fpath = os.path.join(base, f"brain{i}.png")
            if os.path.exists(fpath):
                try:
                    img = Image.open(fpath).convert("RGBA").resize((100, 100))
                    self.brain_photo[key] = ImageTk.PhotoImage(img)
                except:
                    self.brain_photo[key] = None
            else:
                self.brain_photo[key] = None

        self.image_item = None
        self.brain_items = {}
        self.brain_label_items = {}

        # Create brain icons
        for idx, (method, bx) in enumerate(
                zip(["Method 1", "Method 2", "Method 3"], self.brain_xs)):

            lbl = ["Model A", "Model B", "Model C"][idx]
            t = self.canvas.create_text(
                bx, self.brain_y + 75,
                text=lbl, font=("Arial", 13, "bold")
            )
            self.brain_label_items[method] = t

            if self.brain_photo[method] is None:
                r = 50
                oval = self.canvas.create_oval(
                    bx - r, self.brain_y - r,
                    bx + r, self.brain_y + r,
                    fill=BRAIN_COLORS[method], outline=""
                )
                num = self.canvas.create_text(
                    bx, self.brain_y,
                    text=str(idx + 1),
                    fill="white",
                    font=("Arial", 20, "bold")
                )
                self.brain_items[method] = (oval, num)
                for it in (oval, num):
                    self.canvas.tag_bind(it, "<Button-1>",
                                         lambda e, m=method: self.handle_brain_click(m))
            else:
                iid = self.canvas.create_image(bx, self.brain_y,
                                               image=self.brain_photo[method])
                self.brain_items[method] = iid
                self.canvas.tag_bind(iid, "<Button-1>",
                                     lambda e, m=method: self.handle_brain_click(m))

        # Buttons
        btn_frame = tk.Frame(center_frame, bg="")
        btn_frame.pack(pady=10)

        self.prev_button = tk.Button(btn_frame, text="Previous Image",
                                     width=16, command=self.prev_image)
        self.pred_button = tk.Button(btn_frame, text="Predict",
                                     width=16, command=self.predict_current)
        self.next_button = tk.Button(btn_frame, text="Next Image",
                                     width=16, command=self.next_image)

        self.prev_button.grid(row=0, column=0, padx=20)
        self.pred_button.grid(row=0, column=1, padx=20)
        self.next_button.grid(row=0, column=2, padx=20)

        self.redraw_scene()

    # ------------------------------------------------
    # Branch lines
    # ------------------------------------------------
    def redraw_scene(self):
        self.canvas.delete("branch")
        mid_y = (self.img_y + self.brain_y) // 2

        self.canvas.create_line(self.img_x, self.img_y + 90,
                                self.img_x, mid_y,
                                width=3, fill="#666", tags="branch")

        self.canvas.create_line(self.brain_xs[0], mid_y,
                                self.brain_xs[-1], mid_y,
                                width=3, fill="#666", tags="branch")

        for bx in self.brain_xs:
            self.canvas.create_line(bx, mid_y,
                                    bx, self.brain_y - 50,
                                    width=3, fill="#666", tags="branch")

    # ------------------------------------------------
    # Show image
    # ------------------------------------------------
    def show_image(self):
        path, label = self.images[self.image_index]

        pil = Image.open(path).convert("L").resize((180, 180))
        self.current_pil = pil
        self.current_label = label

        if self.image_item:
            self.canvas.delete(self.image_item)

        self.tk_img = ImageTk.PhotoImage(pil)
        self.image_item = self.canvas.create_image(
            self.img_x, self.img_y, image=self.tk_img
        )

        self.canvas.itemconfigure(
            self.image_label_text,
            text=f"Image #{self.image_index + 1}"
        )

        self.prev_button.config(state=("disabled" if self.image_index == 0 else "normal"))
        self.next_button.config(state=("disabled" if self.image_index == len(self.images) - 1 else "normal"))
        self.pred_button.config(state=("disabled" if self.predicted_flags[self.image_index] else "normal"))

        self.redraw_scene()

    # ------------------------------------------------
    # Navigation
    # ------------------------------------------------
    def prev_image(self):
        if self.image_index > 0:
            self.image_index -= 1
            self.show_image()

    def next_image(self):
        if self.image_index < len(self.images) - 1:
            self.image_index += 1
            self.show_image()

    # ------------------------------------------------
    # Predict
    # ------------------------------------------------
    def predict_current(self):
        if self.predicted_flags[self.image_index]:
            return

        self.predicted_flags[self.image_index] = True
        self.pred_button.config(state="disabled")

        for method, model in models_dict.items():
            _ = predict(model, self.current_pil)

    # ------------------------------------------------
    # Popup on brain click
    # ------------------------------------------------
    def handle_brain_click(self, method):
        if not self.predicted_flags[self.image_index]:
            messagebox.showinfo("Predict first", "Please click the Predict button before selecting a model.")
            return

        self.show_prediction_popup(method)

    def show_prediction_popup(self, method):
        pred, probs = predict(models_dict[method], self.current_pil)

        popup = tk.Toplevel(self.master)
        popup.title(f"{method} Prediction")
        tk.Label(popup, text=f"Predicted: {pred}",
                 font=("Arial", 28, "bold")).pack(pady=8)

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(range(10), probs, color=BRAIN_COLORS[method])
        ax.set_xlabel("Digit")
        ax.set_ylabel("Probability")
        ax.set_title(f"{method} Probability Distribution")

        canvas = FigureCanvasTkAgg(fig, master=popup)
        canvas.get_tk_widget().pack()
        canvas.draw()


# ------------------------------------------------
# Run
# ------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = MNISTRaceGUI(root)
    root.mainloop()
