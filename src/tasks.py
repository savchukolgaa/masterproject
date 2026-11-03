"""Task set shared by the model selection test and data collection.

Each task type has 10 distinct phrasings. Success checks use the accepted answers;
b_one_tool tasks also name the tool they are expected to use.
"""

# task_type -> list of (task, accepted answers, expected tool for b_one_tool)
TASKS = {
    "a_no_tool": [
        ("What is the capital of France?", ["paris"], None),
        ("Tell me the capital city of Japan.", ["tokyo"], None),
        ("How many days does a week have?", ["7", "seven"], None),
        ("Which planet is known as the Red Planet?", ["mars"], None),
        ("What is the largest ocean on Earth?", ["pacific"], None),
        ("Who wrote the play Romeo and Juliet?", ["shakespeare"], None),
        ("What gas do plants absorb from the air for photosynthesis?",
         ["carbon dioxide", "co2"], None),
        ("How many continents are there?", ["7", "seven"], None),
        ("In which country is the Eiffel Tower located?", ["france"], None),
        ("At what temperature in degrees Celsius does water boil at sea level?", ["100"], None),
    ],
    "b_one_tool": [
        ("Calculate 1234 * 5678.", ["7006652"], "calculator"),
        ("What is 987 multiplied by 654?", ["645498"], "calculator"),
        ("According to the lab documents, in what year was Project Aurora started?",
         ["2021"], "search_documents"),
        ("Who leads Project Aurora, according to the lab documents?",
         ["kovalenko"], "search_documents"),
        ("What is 2048 divided by 16?", ["128"], "calculator"),
        ("Compute 15% of 840.", ["126"], "calculator"),
        ("What is 37 to the power of 3?", ["50653"], "calculator"),
        ("How many members does the research team have, according to the lab documents?",
         ["9", "nine"], "search_documents"),
        ("On which floor of its building is the lab located, according to the lab documents?",
         ["4th", "fourth"], "search_documents"),
        ("What is the name of the lab's largest public dataset?",
         ["logbench"], "search_documents"),
    ],
    "c_multi_tool": [
        ("Find the annual budget of Project Aurora in the lab documents, "
         "then calculate the monthly budget.", ["15500"], None),
        ("Find in the lab documents how many servers the Helios cluster has and how much "
         "RAM each server has, then calculate the total RAM of the cluster in GB.", ["768"], None),
        ("Using the lab documents, find the annual budgets of Project Aurora and Project "
         "Borealis and calculate their combined budget.", ["258000"], None),
        ("Look up the Helios cluster's average power consumption and the lab's electricity "
         "price in the lab documents, then calculate the electricity cost per hour in euros.",
         ["1.05"], None),
        ("Using the lab documents, find how many servers Project Borealis uses and how much "
         "RAM each Helios server has, then calculate the total RAM used by Borealis in GB.",
         ["192"], None),
        ("Find the number of servers in the Helios cluster and the number of processors per "
         "server in the lab documents, then calculate how many processors the cluster has.",
         ["24"], None),
        ("Find the electricity price and the Helios power consumption in the lab documents, "
         "then calculate the electricity cost of running Helios for 24 hours.", ["25.2"], None),
        ("According to the lab documents, how many conference papers and journal articles "
         "did the lab publish in 2024 in total?", ["9", "nine"], None),
        ("Find the annual budget of Project Borealis in the lab documents and calculate its "
         "quarterly budget.", ["18000"], None),
        ("How much larger is Project Aurora's annual budget than Project Borealis's, "
         "according to the lab documents?", ["114000"], None),
    ],
}
