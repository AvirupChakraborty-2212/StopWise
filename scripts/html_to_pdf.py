"""Generate IE624_StopWise_Report.pdf from IE624_StopWise_Report.html using Selenium headless Chrome/Edge."""

import base64
import os
import sys

def convert():
    html_file = os.path.abspath("IE624_StopWise_Report.html")
    pdf_file = os.path.abspath("IE624_StopWise_Report.pdf")

    if not os.path.exists(html_file):
        print("HTML file not found.")
        return False

    # Try Chrome first, then Edge
    drivers = []
    
    # 1. Chrome
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options as ChromeOptions
        from selenium.webdriver.chrome.service import Service as ChromeService
        opts = ChromeOptions()
        opts.add_argument("--headless=new")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-dev-shm-usage")
        opts.add_argument("--run-all-compositor-stages-before-draw")
        driver = webdriver.Chrome(options=opts)
        drivers.append(driver)
    except Exception as e:
        # print("Chrome init failed:", e)
        pass

    # 2. Edge
    if not drivers:
        try:
            from selenium import webdriver
            from selenium.webdriver.edge.options import Options as EdgeOptions
            opts = EdgeOptions()
            opts.add_argument("--headless=new")
            opts.add_argument("--disable-gpu")
            opts.add_argument("--no-sandbox")
            opts.add_argument("--disable-dev-shm-usage")
            driver = webdriver.Edge(options=opts)
            drivers.append(driver)
        except Exception as e:
            # print("Edge init failed:", e)
            pass

    if not drivers:
        print("Could not initialize Chrome or Edge driver.")
        return False

    driver = drivers[0]
    try:
        print(f"Loading {html_file}...")
        driver.get(f"file:///{html_file.replace(os.sep, '/')}")
        
        # Give KaTeX and images 2 seconds to render
        import time
        time.sleep(2)

        from selenium.webdriver.common.print_page_options import PrintOptions
        print_options = PrintOptions()
        print_options.orientation = "portrait"
        print_options.background = True
        print_options.shrink_to_fit = True
        
        print("Printing to PDF...")
        pdf_base64 = driver.print_page(print_options)
        
        with open(pdf_file, "wb") as f:
            f.write(base64.b64decode(pdf_base64))
            
        print(f"Successfully created PDF: {pdf_file} ({os.path.getsize(pdf_file)} bytes)")
        return True
    except Exception as e:
        print("Error during print_page:", e)
        return False
    finally:
        driver.quit()

if __name__ == "__main__":
    success = convert()
    sys.exit(0 if success else 1)
