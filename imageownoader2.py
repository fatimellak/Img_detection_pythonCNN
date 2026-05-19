from selenium import webdriver
from selenium.webdriver.edge.service import Service
from bs4 import BeautifulSoup
import urllib.request
import time

query = "banana apple images"
site = f"https://www.google.com/search?tbm=isch&q={query}"

service = Service(r"C:\chromedriver.exe")
driver = webdriver.Chrome(service=service)

driver.get(site)

scroller = 0

while scroller < 5:
    driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
    time.sleep(2)
    scroller += 1

soup = BeautifulSoup(driver.page_source, "html.parser")
driver.close()

img_tags = soup.find_all("img")

image_no = 0

for img in img_tags:
    try:
        url = img.get("src")
        if url and url.startswith("http"):
            urllib.request.urlretrieve(url, f"images_{image_no}.jpg")
            print("downloaded:", image_no)
            image_no += 1
    except Exception as e:
        print("Error downloading image:", e)