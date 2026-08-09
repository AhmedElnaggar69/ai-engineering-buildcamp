import time
from concurrent.futures import ProcessPoolExecutor
def sum_of_sq(n):
    return sum(i * i for i in range(n))

if __name__ == "__main__":
    nums = [10000000, 20000000, 30000000, 40000000]
    start = time.time()
    with ProcessPoolExecutor() as executor:
        results = list(executor.map(sum_of_sq, nums))
    end = time.time()
    print(results, end - start)