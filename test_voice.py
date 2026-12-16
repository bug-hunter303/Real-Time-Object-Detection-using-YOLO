import multiprocessing
import time

from modules.voice import speech_worker


if __name__ == "__main__":

    urgent_queue = multiprocessing.Queue()
    normal_queue = multiprocessing.Queue()
    completed_queue = multiprocessing.Queue()

    process = multiprocessing.Process(
        target=speech_worker,
        args=(urgent_queue, normal_queue, completed_queue)
    )

    process.start()

    time.sleep(2)

    urgent_queue.put((
        ("cell phone", "left"),
        "Cell phone detected on your left"
    ))

    print("Cellphone test message sent!")

    time.sleep(5)

    urgent_queue.put(None)
    normal_queue.put(None)

    process.join()

    print("Test completed.")