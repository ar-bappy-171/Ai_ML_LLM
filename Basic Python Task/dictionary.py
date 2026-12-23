trainee1 = { "name" : "Asibur Rahman Bappy" , "department" : "EEE" , "university" : "AUST" , "city" : "Dhaka" }

trainee2 = { "name" : "GM SAROWAR" , "department" : "EEE" , "university" : "No_Idea" , "city" : "Dhaka" }

trainees = {1: trainee1 , 2: trainee2}

#print (trainee ["name"])

while True:
	person =(input ("Enter which person (Type x to exit):"))

	if person == "x":
		print("Exit")
		break

	if not person.isdigit() or int(person) not in trainees:
		print ("Person not found !!!!")
		continue

	trainee = trainees [int(person)]


	print ("Available keys :" , " , " .join (trainee.keys()))

	key = input ("Enter yuor key (Type x to exit): ")

	if key == "x":
		print ("Exit")
		break
	elif key in trainee:
		print (f"{key} : {trainee[key]}")
	else:
		print ("Information not found !!!")
