import threading
import queue
import time

q = queue.Queue()

def worker():
    while True:
	# Remove an item from the queue and store it in 'item'
        item = q.get()
        print(f'Working on {item}')
        q.put(500)
        time.sleep(1)
        print(f'Finished {item}')
        #q.task_done()


def IN():
	print("IN START")
	time.sleep(1)
	print("IN END")

# Turn-on the worker thread.
threading.Thread(target=worker, daemon=True).start()

# Send thirty task requests to the worker.
for item in range(5):
    q.put(item)

# Block until all tasks are done.
#q.join()
print('All work completed')
q.join()
