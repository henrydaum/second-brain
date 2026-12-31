description: Run a long job on another of the person's computers: try a piece, start it there, let a task wait, bring back the result. Or build a plugin there.

# Run a long job on another computer

Use this when work that takes more than a few minutes belongs on another of the person's computers,
because its files, its programs or its graphics card are there: converting films, a long build,
training a model. A command run from here is cut off after ten minutes, so a long job is started
there and a task waits for it, while you stay free to talk.

The code below is for run_python. `win = sdk.node("Windows")` is that computer's SDK, and a relative
path given to it is in the workspace there.

## 1. See that it can be done there

- sdk.network.nodes() lists the computers. sdk.network.ping("Windows") says whether it answers now.
- Is the program there? win.proc.run(["ffmpeg", "-version"])
- Are the files there? If not: sdk.network.copy("film.mov", "Windows:jobs/film.mov")
- When you find out what a computer is good for (a graphics card, a big disk), remember it.

## 2. Try a small piece

Convert ten seconds of the film first, with win.proc.run(..., cwd="jobs"), and look at what came
out. run_on_node("Windows", "read_file", {"path": "jobs/frame.png"}) shows you a picture that is
there. A wrong option comes up now and not in an hour, and you learn how long the whole will take.

## 3. Start it

    win = sdk.node("Windows")
    job = win.proc.start(["ffmpeg", "-y", "-i", "film.mov", "film.mp4"], cwd="jobs", label="Convert film.mov")
    print(job["id"])

This returns at once, and the job goes on there by itself. If it needs a yes, the person is asked
here. Keep the id: it is how you ask about the job later, from any script.

## 4. Let a task wait for it

    start_task(title="Wait for film.mov", fork=False, prompt=<this brief>)

    A job is running on the computer Windows. Wait until it is over, with run_python(timeout=3600)
    and this code:

        import time
        win = sdk.node("Windows")
        while win.proc.status("<id>")["running"]:
            time.sleep(20)
        print(win.proc.status("<id>"))

    Run it again if the hour is up before the job is, or if Windows was away for a moment. Then
    report the job's code and the last lines of its output, and nothing else.

Tell the person what is running and how long it should take, and end your turn: the report wakes
you. If they ask before that, win.proc.status("<id>")["output"] is the end of what the job printed.
win.proc.stop("<id>") ends it.

## 5. Check the result and bring it back

A code of 0 is no proof. See that the file is there and about as big as the small piece made you
expect (win.fs.stat), and look at some of it. If it is wanted here, copy it:
sdk.network.copy("Windows:jobs/film.mp4", "film.mp4"). Delete what you copied there only for the
job, and tell the person where the result is.

## If the work will come back, build a plugin there

Work that the person will want again, or that needs a queue, progress or a second try, is better as
a plugin on that computer. Follow the write-a-plugin skill and run each tool there:

    run_on_node("Windows", "write_file", {"path": "plugins/render.py", "text": ...})
    run_on_node("Windows", "validate", {"path": "render.py"})

- The method that takes a job returns at once and does the work on a thread,
  sdk.threading.start("_work", {...}), which has no time limit. A second method says how far it is,
  and a task can wait on that one as in step 4.
- In the thread too, a program that may take more than ten minutes needs sdk.proc.start and a loop
  that looks at sdk.proc.status.
- Keep what is still to be done in a file, and go on with it in on_load. A restart then loses
  nothing, if the person chose Always allow for the program it runs: nobody may be there to ask.
- sdk.network.use("render", "Windows") makes it a plugin here, and its tools yours.

## Mistakes to avoid

- run_command or proc.run for the whole job. Both stop it after ten minutes at the latest.
- Waiting in your own turn, or looking again and again. The person can't talk with you meanwhile.
- Handing the job to the agent there with message_node. Nobody can say yes to anything for it.
- Taking a restart for a failed job. When Second Brain there restarts or is updated, its jobs end:
  the code is 1, or proc.status says not_found. Look at what was made, and start it again.
