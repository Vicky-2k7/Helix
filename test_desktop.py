import time, pytest
from app import *


def walk(parent):
    for w in parent.winfo_children():
        yield w
        yield from walk(w)


@pytest.mark.parametrize("size", ["980x680", "1280x840"])
def test_journey(tmp_path, monkeypatch, size):
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop unavailable")
    path = tmp_path / "workspace.db"
    app = Helix(r, path)
    r.geometry(size)
    r.update()
    problems = []
    monkeypatch.setattr(mb, "showerror", lambda *a, **kw: problems.append(a))
    monkeypatch.setattr(mb, "askyesno", lambda *a, **kw: True)

    def click(name):
        b = next(
            w for w in walk(r) if isinstance(w, tk.Button) and w["text"].endswith(name)
        )
        assert b.winfo_ismapped(), name
        b.invoke()
        r.update()
        assert not problems, problems

    def widget(cls):
        return next(w for w in walk(app.body) if isinstance(w, cls))

    def wait():
        limit = time.time() + 25
        while app.busy and time.time() < limit:
            r.update()
            time.sleep(0.025)
        assert not app.busy and not problems, problems

    try:
        for name in PAGES:
            click(name)
            for w in walk(r):
                if isinstance(w, tk.Button):
                    assert w.winfo_ismapped(), w["text"]
        click("Data studio")
        entry = widget(tk.Entry)
        entry.delete(0, "end")
        entry.insert(0, "73")
        click("Generate")
        assert app.sc.seed == 73
        seedfile = tmp_path / "s.json"
        monkeypatch.setattr(fd, "asksaveasfilename", lambda **kw: str(seedfile))
        monkeypatch.setattr(fd, "askopenfilename", lambda **kw: str(seedfile))
        click("Save seed")
        click("Open seed")
        click("Timeline")
        click("›")
        click("‹")
        click("Leakage lab")
        click("Run isolated comparison")
        assert not app.db.history()
        click("Model lab")
        click("Train models")
        click("Cancel training")
        wait()
        assert not app.db.history()
        click("Train models")
        wait()
        box = widget(ttk.Combobox)
        box.set("Forest")
        box.event_generate("<<ComboboxSelected>>")
        r.update()
        slider = widget(tk.Scale)
        slider.set(62)
        slider.event_generate("<ButtonRelease-1>")
        r.update()
        assert app.cut == 0.62
        click("Freeze selection")
        click("Reveal final results")
        assert app.lock["kind"] == "Forest" and app.lock["report"]["metrics"]["n"] > 0
        click("Error explorer")
        box = widget(ttk.Combobox)
        box.set("Missed")
        box.event_generate("<<ComboboxSelected>>")
        r.update()
        click("Light theme")
        click("Dark theme")
        click("Run history")
        click("Reports")
        monkeypatch.setattr(fd, "askdirectory", lambda: str(tmp_path))
        click("Export report")
        assert list(tmp_path.glob("*/scores.csv"))
        backup = tmp_path / "snapshot.db"
        monkeypatch.setattr(fd, "asksaveasfilename", lambda **kw: str(backup))
        monkeypatch.setattr(fd, "askopenfilename", lambda **kw: str(backup))
        click("Back up")
        click("Restore")
        assert app.lock["report"]
    finally:
        app.close()
    r = tk.Tk()
    app = Helix(r, path)
    try:
        assert app.lock["cut"] == 0.62 and app.sc.seed == 73
        app.go(3)
        r.update()
        assert not any(
            w["text"] == "Reveal final results"
            for w in walk(r)
            if isinstance(w, tk.Button)
        )
    finally:
        app.close()


def test_pointer_and_keyboard(tmp_path):
    try:
        r = tk.Tk()
    except tk.TclError:
        pytest.skip("No display")
    app = Helix(r, tmp_path / "desktop.db")
    r.update()
    try:
        for page in [1, 2, 3, 4, 5, 6, 7, 0]:
            b = app.nav[page]
            for event in ["<Enter>", "<ButtonPress-1>", "<ButtonRelease-1>"]:
                b.event_generate(event, x=16, y=10)
                r.update()
            assert app.page == page
        r.focus_force()
        r.update()
        r.event_generate("<Alt-KeyPress-3>")
        r.update()
        assert app.page == 2
        r.geometry("1000x700")
        r.update()
        r.geometry("1280x820")
        r.update()
        assert app.root.winfo_width() == 1280
    finally:
        app.close()
