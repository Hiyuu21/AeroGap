from openaq import OpenAQ

client = OpenAQ(api_key="18826764db1446811c6077b8e508548073d5de53d3e3c8ec886e90e078e8ddc2")
# print(client.locations.list(countries_id=2, limit=10))
x = [6551644,6308396,3331918,3400978,6488126,6531214]
for i in range(len(x)):
    print(client.locations.get(x[i]), "\n")

client.close()

# py scripts/fetch_meteo_forecast.py --station 6551644 --lat 2.98987 --lon 101.54899