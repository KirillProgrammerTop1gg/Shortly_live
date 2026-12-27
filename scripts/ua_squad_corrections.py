"""Corrections for UA-SQuAD questions whose translation changed the meaning.

SQuAD 2.0 marks these questions as unanswerable, but the Ukrainian wording asks for
something that the paragraph does state. The errors were found by reading every question
of the evaluation set next to its English original.
"""

# question_id: (English wording of the Ukrainian question, Ukrainian answers, English answers)
ANSWERABLE = {
    "5ad3f4b1604f3c001a3ff953": (
        "Whom did the Normans replace as the ruling class?",
        ["англосаксів"], ["the Anglo-Saxons"],
    ),
    "5ad4a110ba00c4001a268e63": (
        "What is retained after the pathogen has been eliminated?",
        ["імунологічної пам'яті", "покращена відповідь"],
        ["immunological memory", "improved response"],
    ),
    "5ad3bb68604f3c001a3feec5": (
        "What was the significance of the victory at Fort Niagara for the British?",
        ["відрізала французькі форти", "успішно відрізала французькі форти на кордоні"],
        ["cut off the French frontier forts"],
    ),
    "5ad27081d7d075001a429454": (
        "In which Irish city can several signs of Huguenot presence still be seen?",
        ["Корк", "Дубліні"], ["Cork", "Dublin"],
    ),
    "5a0c817df5590b0018dab459": (
        "Which country is the second-largest producer of soybeans in the world?",
        ["Бразилія"], ["Brazil"],
    ),
    "5ad40c2d604f3c001a400049": (
        "Which Mongolian system was part of the compromise in Kublai Khan's government?",
        ["монгольським патримоніальним феодалізмом", "патримоніальним феодалізмом"],
        ["Mongolian patrimonial feudalism", "patrimonial feudalism"],
    ),
    "5a679f83f038b7001ab0c366": (
        "What happened to schools after Malaysia's independence in 1957?",
        ["передати свою власність і бути асимільованими в систему національних шкіл",
         "стали \"Національного типу\""],
        ["surrender their properties and be assimilated into the National School system",
         "become \"National Type\" schools"],
    ),
    "5acfa31377cf76001a685683": (
        "Who wrote the New York Times bestseller titled The Closing of the American Mind?",
        ["Алан Блум"], ["Allan Bloom"],
    ),
    "5a838676e60761001a2eb766": (
        "How many auricles do lobates have?", ["чотири"], ["four"],
    ),
    "5ad0470477cf76001a686f82": (
        "What other business districts are there in Los Angeles itself?",
        ["Даунтаун Лос-Анджелеса", "Сентурі Сіті, Вествуд та Ворнер-Центр", "Сентурі Сіті",
         "Вествуд", "Ворнер-Центр"],
        ["Downtown Los Angeles", "Century City, Westwood and Warner Center", "Century City",
         "Westwood", "Warner Center"],
    ),
}

# The Ukrainian wording can be answered or not, depending on how it is read, so these
# questions are left out of the scores in both languages.
AMBIGUOUS = {
    "5a38b819a4b263001a8c18c8",  # problems that "included" more oil supplies and threats
    "5a1c539bb4fb5d00187145fe",  # "city proper" became "city"
    "5ad15676645df0001a2d17f9",  # "not increasingly" became "increasingly"
}
