"""
Timeout Wrapper for LLM API Calls - THREAD-SAFE VERSION
Works with both main thread and ThreadPoolExecutor
"""

import threading
from typing import Any, Callable
from functools import wraps


class TimeoutException(Exception):
    """Exception raised when a function call times out"""
    pass


class TimeoutWrapper:
    """Wrapper to add timeout to any function call - THREAD-SAFE"""
    
    @staticmethod
    def call_with_timeout(func: Callable, timeout_seconds: int, *args, **kwargs) -> Any:
        """
        Call a function with a timeout - WORKS IN THREADS
        
        Args:
            func: Function to call
            timeout_seconds: Timeout in seconds
            *args: Positional arguments for func
            **kwargs: Keyword arguments for func
            
        Returns:
            Result of func call
            
        Raises:
            TimeoutException: If call exceeds timeout
        """
        result = [None]
        exception = [None]
        
        def target():
            try:
                result[0] = func(*args, **kwargs)
            except Exception as e:
                exception[0] = e
        
        thread = threading.Thread(target=target)
        thread.daemon = True
        thread.start()
        thread.join(timeout_seconds)
        
        if thread.is_alive():
            # Thread is still running after timeout
            raise TimeoutException(f"Function call exceeded {timeout_seconds}s timeout")
        
        if exception[0]:
            raise exception[0]
        
        return result[0]
    
    @staticmethod
    def decorator(timeout_seconds: int):
        """
        Decorator version for easier use
        
        Usage:
            @TimeoutWrapper.decorator(300)
            def my_function():
                ...
        """
        def wrapper(func):
            @wraps(func)
            def inner(*args, **kwargs):
                return TimeoutWrapper.call_with_timeout(func, timeout_seconds, *args, **kwargs)
            return inner
        return wrapper


# Usage example:
if __name__ == "__main__":
    import time
    
    # Test timeout
    try:
        result = TimeoutWrapper.call_with_timeout(
            time.sleep,
            2,  # timeout_seconds
            5   # argument to time.sleep (will timeout after 2 seconds)
        )
    except TimeoutException as e:
        print(f"Timeout worked: {e}")
    
    # Test successful call
    result = TimeoutWrapper.call_with_timeout(
        lambda x: x * 2,
        5,   # timeout_seconds
        21   # argument to lambda
    )
    print(f"Result: {result}")
    
    # Test in thread (like ThreadPoolExecutor does)
    from concurrent.futures import ThreadPoolExecutor
    
    def test_func():
        return TimeoutWrapper.call_with_timeout(
            lambda: time.sleep(1) or "Success!",
            3
        )
    
    with ThreadPoolExecutor(max_workers=2) as executor:
        future = executor.submit(test_func)
        result = future.result()
        print(f"Thread test result: {result}")