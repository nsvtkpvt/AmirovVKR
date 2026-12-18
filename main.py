import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from modules import archive, imagenet, vehicleview
from modules.config import (
    CLASSIFIERS, COCO_DATA, COCO_NAME, DATASETS, DETECTORS, EXAMPLE,
    SEGMENTATION, UI
)
from modules.drawing import draw_panels
from modules.datasets import files, read_index
from modules.engine import analyze, objects_for_selection
from modules.maskview import draw_masks


class Viewer:
    def __init__(self, app):
        self.app = app
        app.title(UI["testtitle"])
        app.geometry("1190x785")
        app.minsize(910, 610)
        self.pool = ThreadPoolExecutor(1)
        self.version = 0
        self.job = None
        self.result = None
        self.paths = files(EXAMPLE.parent)
        self.index = self.paths.index(EXAMPLE)
        self.personal = self.paths, self.index
        self.positions = {}
        self.refs = {}
        self.targets = [None]
        self.coco_index = 0
        self.coco_size = 0
        self.coco_id = None
        self.vehicle_index = 0
        self.thresholds = {"detect": 25, "segment": 25}
        self.mode = "detect"
        self.build_controls()
        self.build_navigation()
        self.build_results()
        app.protocol("WM_DELETE_WINDOW", self.close)
        self.switch()

    #функция создания панели выбора режима и модели
    def build_controls(self):
        app = self.app
        self.header = ttk.Frame(app, padding=(12, 8, 12, 4))
        self.header.pack(fill="x")
        self.controls = ttk.Frame(app, padding=(12, 2, 12, 6))
        self.controls.pack(fill="x")
        self.nav = ttk.Frame(app, padding=(12, 3))
        self.nav.pack(fill="x")
        self.modes = self.menu(self.header, "mode", UI["modes"], 18, self.switch)
        self.source = self.menu(self.header, "input", self.sources(), 23, self.dataset)
        self.detector = self.menu(self.header, "det", [*DETECTORS, UI["all"]], 18, self.reset)
        self.model = self.menu(self.controls, "classifier", [UI["all"], *CLASSIFIERS], 17, self.run)
        self.colors = self.menu(self.controls, "source", [UI["both"], "MAD-Cars", "VCoR"], 14, self.run)
        self.target = self.menu(self.header, "target", [UI["objectsall"]], 28, self.run)
        self.group = self.menu(self.header, "filter", UI["groups"], 24, self.reset_group)
        self.group.current(1)
        self.vehicle_group = self.menu(self.header, "vehiclegroup",
            [UI["vehicleall"], UI["car"], UI["motorcycle"], UI["bus"], UI["truck"]], 20, self.reset_group)
        self.cut = self.slider("count", 1, 25)
        self.minimum = self.slider("brandmin", 0, 0)

    #функция создания кнопок перехода между фотографиями
    def build_navigation(self):
        self.topfive = tk.BooleanVar(self.app)
        self.more = ttk.Checkbutton(self.nav, text=imagenet.TEXT["pred"],
                                    variable=self.topfive, command=self.run)
        self.buttons = ttk.Frame(self.nav)
        for key, action in [("folder", self.folder), ("view", self.open)]:
            ttk.Button(self.buttons, text=UI[key], command=action).pack(side="left", padx=2)
        self.find = ttk.Frame(self.nav)
        ttk.Label(self.find, text="ID").pack(side="left")
        self.entry = ttk.Entry(self.find, width=13)
        self.entry.pack(side="left", padx=5)
        self.entry.bind("<Return>", self.jump)
        ttk.Button(self.find, text=UI["go"], command=self.jump).pack(side="left")
        for key, delta in [("next", 1), ("back", -1)]:
            ttk.Button(self.nav, text=UI[key], command=lambda d=delta: self.move(d)).pack(side="right", padx=2)
        self.counter = ttk.Label(self.nav, anchor="center")
        self.counter.pack(side="right", padx=14)

    def build_results(self):
        app = self.app
        self.status = ttk.Label(app, anchor="center", padding=5)
        self.status.pack(fill="x")
        self.note = ttk.Label(app, anchor="center", padding=6)
        self.note.pack(side="bottom", fill="x")
        bottom = ttk.Frame(app, padding=(10, 0))
        bottom.pack(side="bottom", fill="x")
        self.table = ttk.Treeview(bottom, show="headings", height=4)
        for orient, axis, side in (("vertical", "y", "right"), ("horizontal", "x", "bottom")):
            bar = ttk.Scrollbar(bottom, orient=orient, command=getattr(self.table, axis+"view"))
            self.table.configure(**{axis+"scrollcommand": bar.set})
            bar.pack(side=side, fill=axis)
        self.table.pack(fill="x")
        self.table.bind("<ButtonRelease-1>", self.pick)
        self.legend = ttk.Label(app, anchor="center", padding=4)
        self.legend.pack(fill="x", side="bottom")
        self.canvas = tk.Canvas(app, background="#12283b", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=10)
        self.canvas.bind("<Configure>", self.redraw)
        for key, delta in (("<Left>", -1), ("<Right>", 1)):
            app.bind(key, lambda e, d=delta: self.move(d) if e.widget not in (self.entry, self.cut, self.minimum) else None)

    def menu(self, parent, key, values, width, action):
        frame = ttk.Frame(parent)
        ttk.Label(frame, text=UI[key]).pack(anchor="w")
        box = ttk.Combobox(frame, values=values, state="readonly", width=width)
        box.current(0)
        box.pack()
        box.bind("<<ComboboxSelected>>", action)
        return box

    #функция настройки порога уверенности с помощью ползунка
    def slider(self, key, low, initial):
        frame = ttk.Frame(self.controls)
        title = ttk.Label(frame)
        title.pack(anchor="w")
        def update(value):
            v = int(value)
            title.config(text=UI[key]+"   "+(str(v)+"%" if v else UI["off"]))
        bar = tk.Scale(frame, from_=low, to=99, orient="horizontal", length=194,
                       showvalue=False, command=update, highlightthickness=0)
        bar.set(initial)
        update(initial)
        bar.pack()
        bar.bind("<ButtonRelease-1>", self.change)
        bar.bind("<KeyRelease>", self.change)
        return bar

    def change(self, event):
        if event.widget is self.cut:
            self.thresholds[self.mode] = self.cut.get()
            self.reset()
        else:
            self.run()

    #функция выбора доступных наборов данных для текущего режима
    def sources(self):
        if self.mode == "vehicle":
            return [COCO_NAME, *imagenet.FOLDERS]
        folder = self.personal[0][0].parent
        options = [UI["folder"] + " " + (folder.name or folder.anchor)]
        for name, spec in DATASETS.items():
            if spec["type"] != "coco" or self.mode in ("detect", "segment"):
                options.append(name)
        return options

    #функция переключения режима работы программы
    def switch(self, event=None):
        self.mode = ("detect", "classify", "segment", "vehicle")[self.modes.current()]
        options = self.sources()
        if self.source.get() not in options:
            self.source.set(options[0])
        self.source.config(values=options)
        if self.mode in self.thresholds:
            self.cut.set(self.thresholds[self.mode])
        self.dataset()

    def dataset(self, event=None):
        self.coco = self.source.get() == COCO_NAME
        self.archived = self.coco and self.mode == "detect"
        self.refs = {}
        if self.mode == "vehicle" and self.coco:
            self.reset()
            return
        if self.source.current() == 0:
            self.paths, self.index = self.personal
        elif not self.archived:
            name = self.source.get()
            self.paths, self.refs = read_index(name)
            if self.coco:
                self.coco_positions = {int(path.stem): i for i, path in enumerate(self.paths)}
                if self.coco_id is None:
                    self.coco_id = COCO_DATA["initial_id"]
                self.index = self.coco_positions[self.coco_id]
            else:
                self.index = self.positions.setdefault(name, 0)
        if self.archived and self.coco_id is not None:
            self.group.current(0)
            self.run(requested=self.coco_id)
        else:
            self.reset()

    def layout(self):
        for frame in (self.header, self.controls):
            for child in frame.winfo_children():
                child.pack_forget()
        choices = [self.modes, self.source]
        if self.mode == "vehicle":
            if self.coco:
                choices.append(self.vehicle_group)
        elif self.archived:
            choices.append(self.group)
        else:
            if self.mode == "detect":
                choices.append(self.detector)
                if len(self.targets) > 1:
                    choices.append(self.target)
            if self.mode != "classify":
                choices.append(self.cut)
            if self.mode != "detect" or self.target.current() > 0:
                choices.append(self.model)
                if self.source.current() == 0:
                    choices.append(self.colors)
                if self.source.current() == 0 or "brand" in DATASETS[self.source.get()]["tasks"]:
                    choices.append(self.minimum)
        for choice in choices:
            choice.master.pack(side="left", padx=(0, 12))
        self.find.pack_forget()
        self.buttons.pack_forget()
        self.more.pack_forget()
        if self.coco:
            self.find.pack(side="left")
        elif self.mode == "vehicle":
            self.more.pack(side="left")
        else:
            self.buttons.pack(side="left")

    #функция перехода между снимками или объектами COCO
    def move(self, delta):
        if self.mode == "vehicle" and self.coco:
            self.vehicle_index += delta
        elif self.archived:
            self.coco_index += delta
        else:
            self.index = (self.index + delta) % len(self.paths)
            if self.source.current() == 0:
                self.personal = self.paths, self.index
            elif not self.coco:
                self.positions[self.source.get()] = self.index
        self.reset()

    #функция поиска кадра COCO по номеру
    def jump(self, event=None):
        value = self.entry.get().strip()
        if not value.isdecimal():
            messagebox.showerror(UI["error"], UI["noinput"])
            return
        if self.archived or self.mode == "vehicle":
            self.run(requested=int(value))
        elif int(value) in self.coco_positions:
            self.index = self.coco_positions[int(value)]
            self.reset()
        else:
            messagebox.showerror(UI["error"], UI["noid"])

    def folder(self):
        folder = filedialog.askdirectory(initialdir=self.paths[self.index].parent)
        if folder:
            self.browse(Path(folder), None)

    def open(self):
        file = filedialog.askopenfilename(initialdir=self.paths[self.index].parent,
                                         filetypes=[("Images", "*.jpg *.jpeg *.png *.webp")])
        if file:
            self.browse(Path(file).parent, Path(file))

    def browse(self, folder, selected):
        paths = files(folder)
        if not paths:
            messagebox.showerror(UI["error"], UI["noimages"])
            return
        self.personal = paths, paths.index(selected) if selected else 0
        self.source.config(values=self.sources())
        self.source.current(0)
        self.dataset()

    def reset_group(self, event=None):
        if self.mode == "vehicle":
            self.vehicle_index = 0
        else:
            self.coco_index = 0
        self.reset()

    def reset(self, event=None):
        self.targets = [None]
        self.target.config(values=[UI["objectsall"]])
        self.target.current(0)
        self.run()

    #функция выбора объекта по строке таблицы
    def pick(self, event):
        if self.mode == "detect" and not self.archived and self.target.current() == 0:
            key = self.table.identify_row(event.y)
            if key:
                self.target.current(self.table.index(key)+1)
                self.run()

    #функция запуска обработки снимка или чтения сохранённых ответов
    def run(self, event=None, requested=None):
        self.version += 1
        if self.job is not None:
            self.job.cancel()
        self.result = None
        self.canvas.delete("all")
        self.table.delete(*self.table.get_children())
        self.table.config(columns=())
        self.layout()
        self.counter.config(text="")
        self.note.config(text="")
        if self.mode == "vehicle" and not self.coco:
            path = self.paths[self.index]
            five = self.topfive.get()
            self.counter.config(text=f"{path.name}    {self.index+1} / {len(self.paths)}")
            self.status.config(text=f"{UI['truth']}   {self.refs[path]}")
            self.legend.config(text=imagenet.TEXT["note"].splitlines()[1])
            self.note.config(text=imagenet.TEXT["pred"] if five else UI["vehiclenote"])
            self.job = self.pool.submit(imagenet.frame, self.source.get(), path, five)
        elif self.mode == "vehicle":
            group = ("all","car","motorcycle","bus","truck")[self.vehicle_group.current()]
            self.status.config(text=UI["wait"])
            self.legend.config(text=UI["vehiclehint"])
            self.note.config(text=UI["vehiclenote"])
            self.job = self.pool.submit(vehicleview.frame, group, self.vehicle_index, requested)
        elif self.archived:
            group = ("all", "errors", "single", "multiple", "mixed", "crowd", "empty")[self.group.current()]
            self.status.config(text=UI["wait"])
            self.legend.config(text=UI["cocohint"])
            self.job = self.pool.submit(archive.frame, group, self.coco_index, requested)
        else:
            self.submit_photo()
        self.finish(self.version)

    #функция передачи фотографии и выбранных параметров на обработку
    def submit_photo(self):
        self.status.config(text=UI["loading"])
        path = self.paths[self.index]
        if self.coco:
            self.coco_id = int(path.stem)
            self.entry.delete(0, "end")
            self.entry.insert(0, str(self.coco_id))
        self.counter.config(text=f"{path.name}    {self.index+1} / {len(self.paths)}")
        self.selected = self.targets[self.target.current()]
        self.detectors = list(DETECTORS) if self.detector.get() == UI["all"] else [self.detector.get()]
        models = list(CLASSIFIERS) if self.model.current() == 0 else [self.model.get()]
        if self.source.current() == 0:
            self.tasks = (("brand", "color", "vcor"), ("brand", "color"), ("brand", "vcor"))[self.colors.current()]
        else:
            self.tasks = DATASETS[self.source.get()]["tasks"]
        hints = {
            "detect": UI["legend"],
            "classify": UI["classhint"],
            "segment": UI["maskinfo"].format(name=SEGMENTATION["name"]),
        }
        self.legend.config(text=hints[self.mode])
        self.job = self.pool.submit(analyze, path, self.mode, self.detectors, models, self.tasks,
                                    self.cut.get(), self.minimum.get(), self.selected)

    #функция вывода результата после завершения обработки текущего снимка
    def finish(self, version):
        if self.version != version:
            return
        if not self.job.done():
            self.app.after(70, self.finish, version)
            return
        if self.job.exception():
            self.status.config(text=UI["error"])
            messagebox.showerror(UI["error"], str(self.job.exception()))
            return
        if self.mode == "vehicle" and not self.coco:
            images, panels, rows, columns = self.job.result()
        elif self.mode == "vehicle":
            images, rows, frame, key, self.vehicle_index, size = self.job.result()
            self.coco_id = frame
            panels = None
            columns = UI["vehiclecols"]
            self.entry.delete(0, "end")
            self.entry.insert(0, str(frame))
            self.counter.config(text=f"{self.vehicle_index+1} / {size}")
            self.status.config(text=UI["vehicleinfo"].format(frame=frame,key=key,w=images[1].width,h=images[1].height))
        elif self.archived:
            image, panels, rows, path, self.coco_index, self.coco_size = self.job.result()
            self.coco_id = int(path.stem)
            self.counter.config(text=f"{path.name}    {self.coco_index+1} / {self.coco_size}")
            self.status.config(text=COCO_NAME + " val2017    /    "+self.group.get())
            self.entry.delete(0, "end")
            self.entry.insert(0, str(int(path.stem)))
            columns = UI["cococols"]
            images = [image]
        else:
            images, panels, rows, info = self.job.result()
            if self.mode == "detect":
                self.update_targets(panels)
            path = self.paths[self.index]
            description = path.name
            if path in self.refs and self.mode != "detect" and self.refs[path]:
                description = f"{UI['truth']}   {self.refs[path]}"
            self.status.config(text="     ".join(filter(None, (info, description))))
            columns = self.column_titles()
        self.show_table(columns, rows)
        self.result = images, panels
        self.redraw()

    #функция составления списка обнаруженных объектов
    def update_targets(self, panels):
        self.targets = [None, *objects_for_selection(panels)]
        labels = [UI["objectsall"]]
        for name, number in self.targets[1:]:
            kind = panels[name][number - 1]["kind"]
            labels.append(f"{name} #{number} · {UI[kind]}")
        self.target.config(values=labels)
        self.target.current(self.targets.index(self.selected))
        self.layout()

    def column_titles(self):
        if self.mode == "detect" and not self.selected:
            return [UI["det"], UI["frame"], UI["type"], UI["score"]]
        titles = {"brand": UI["brand"], "color": "MAD-Cars", "vcor": "VCoR"}
        labels = [titles[task] for task in self.tasks]
        if self.mode == "segment":
            labels = [f"{UI[k]} · {label}" for k in ("before", "after") for label in labels]
        if "brand" in self.tasks and self.minimum.get():
            self.note.config(text=UI["low"])
        return [UI["classifier"], *labels]

    def show_table(self, columns, rows):
        five = self.mode == "vehicle" and not self.coco and self.topfive.get()
        self.table.config(height=5 if five else 4)
        self.table.config(columns=[str(i) for i in range(len(columns))])
        for i, col in enumerate(columns):
            self.table.heading(str(i), text=col)
            width = 105 if i == 0 else 183 if "VCoR" in col else 145
            if self.mode == "vehicle":
                width = [45,275,275,275][i] if five else [148,220,150,155,165][i]
            if UI["brand"] in col and self.minimum.get():
                width = 265
            self.table.column(str(i), width=width, minwidth=width, anchor="center")
        for row in rows:
            self.table.insert("", "end", values=row)
        self.table.xview_moveto(0)

    #функция повторной отрисовки изображений в окне программы
    def redraw(self, event=None):
        if self.result is None:
            return
        images, panels = self.result
        if self.mode == "vehicle" and not self.coco:
            draw_panels(self.canvas, images[0], [None], panels, None, UI["original"])
        elif self.mode == "vehicle":
            vehicleview.draw(self.canvas, images)
        elif self.archived:
            archive.draw(self.canvas, images[0], panels)
        elif self.mode == "segment":
            draw_masks(self.canvas, images, UI["captions"])
        else:
            views = [None]
            if self.mode == "detect":
                views = self.detectors if len(self.detectors) == 1 else [None, *self.detectors]
            draw_panels(self.canvas, images[0], views, panels, self.selected, UI["original"])

    def close(self):
        self.version += 1
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.app.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    window.report_callback_exception = lambda kind, error, trace: messagebox.showerror(
        UI["error"], f"{kind.__name__}: {error}"
    )
    Viewer(window)
    window.mainloop()
