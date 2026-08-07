# utils/mapping.py

city_mapping = {
    0: "Ahmedabad",
    1: "Aizawl",
    2: "Amaravati",
    3: "Amritsar",
    4: "Bengaluru",
    5: "Bhopal",
    6: "Brajrajnagar",
    7: "Chandigarh",
    8: "Chennai",
    9: "Coimbatore",
    10: "Delhi",
    11: "Ernakulam",
    12: "Gurugram",
    13: "Guwahati",
    14: "Hyderabad",
    15: "Jaipur",
    16: "Jorapokhar",
    17: "Kochi",
    18: "Kolkata",
    19: "Lucknow",
    20: "Mumbai",
    21: "Patna",
    22: "Shillong",
    23: "Talcher",
    24: "Thiruvananthapuram",
    25: "Visakhapatnam"
}

# reverse mapping (VERY IMPORTANT)
reverse_city_mapping = {v: k for k, v in city_mapping.items()}

# Well-known localities per city, for the location picker. NOTE: the CPCB
# dataset this app is trained on only has ONE monitoring record per city,
# not per locality - so pollutant readings and predictions are the same
# for every zone within a city. Zone is shown for a more natural, local
# picker experience, not because the model treats zones differently.
city_zones = {
    "Ahmedabad": ["City Center", "Navrangpura", "Satellite", "Maninagar", "Bopal", "Vastrapur"],
    "Aizawl": ["City Center", "Chanmari", "Dawrpui", "Bawngkawn", "Zarkawt"],
    "Amaravati": ["City Center", "Thullur", "Undavalli", "Tadepalli"],
    "Amritsar": ["City Center", "Golden Temple Area", "Ranjit Avenue", "Chheharta", "Company Bagh"],
    "Bengaluru": ["City Center", "Whitefield", "Koramangala", "Electronic City", "Indiranagar", "Yeshwanthpur"],
    "Bhopal": ["City Center", "New Market", "Kolar Road", "MP Nagar", "Habibganj"],
    "Brajrajnagar": ["Town Area", "IB Thermal Colony", "Jharsuguda Road"],
    "Chandigarh": ["City Center", "Sector 17", "Sector 22", "Manimajra", "Sector 35"],
    "Chennai": ["City Center", "Adyar", "T Nagar", "Anna Nagar", "Velachery", "Guindy"],
    "Coimbatore": ["City Center", "RS Puram", "Gandhipuram", "Peelamedu", "Saibaba Colony"],
    "Delhi": ["City Center", "Connaught Place", "Dwarka", "Rohini", "Saket", "Anand Vihar"],
    "Ernakulam": ["City Center", "MG Road", "Kaloor", "Kakkanad", "Palarivattom"],
    "Gurugram": ["City Center", "Cyber City", "Sector 29", "DLF Phase 3", "Sohna Road"],
    "Guwahati": ["City Center", "Fancy Bazar", "Paltan Bazar", "Dispur", "Ganeshguri"],
    "Hyderabad": ["City Center", "Secunderabad", "Gachibowli", "Kukatpally", "Banjara Hills"],
    "Jaipur": ["City Center", "Malviya Nagar", "Vaishali Nagar", "C Scheme", "Mansarovar"],
    "Jorapokhar": ["Town Area", "Colliery Area", "Katras Road"],
    "Kochi": ["City Center", "Fort Kochi", "Edappally", "Vyttila", "Kaloor"],
    "Kolkata": ["City Center", "Salt Lake", "Howrah", "Behala", "Park Street"],
    "Lucknow": ["City Center", "Hazratganj", "Gomti Nagar", "Aliganj", "Indira Nagar"],
    "Mumbai": ["City Center", "Andheri", "Bandra", "Chembur", "Powai", "Colaba", "Borivali"],
    "Patna": ["City Center", "Boring Road", "Kankarbagh", "Patliputra Colony", "Danapur"],
    "Shillong": ["City Center", "Police Bazar", "Laitumkhrah", "Nongthymmai"],
    "Talcher": ["Talcher Town", "NTPC Colony", "MCL Colony"],
    "Thiruvananthapuram": ["City Center", "Pattom", "Kowdiar", "Sasthamangalam", "Kazhakkoottam"],
    "Visakhapatnam": ["City Center", "MVP Colony", "Dwaraka Nagar", "Gajuwaka", "Madhurawada"],
}


def get_zones_for_city(city: str) -> list:
    """List of locality names for a city (falls back to a single
    'City Center' entry if the city isn't in city_zones)."""
    return city_zones.get(city, ["City Center"])
