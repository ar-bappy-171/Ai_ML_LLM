class Account:
	def __init__(self, name, balance):
		self.name = name
		self.balance = balance

	def cash_withdraw (self, amount):
		if amount > self.balance:
			return "Not enough balance"
		self.balance = self.balance - amount
		return (f"withdrawn : {amount}")

	def cash_received (self, amount):
		self.balance = self.balance + amount
		return (f"Received : {amount}")

	def check_balance (self):
		return (f"{self.name}'s balance : {self.balance}")

#acc = Account ("Bappy", 5000)

#print (acc.check_balance())
#print (acc.cash_received(2000))
#print (acc.cash_withdraw(1500))
#print (acc.check_balance())

################################## User Input ##################################

name = input ("Enter your name : ")
start = float ( input ("Enater starting balance: "))
acc = Account (name, start)

while True:
	choice = input("\nEnter your choice :")

	if choice == "1":
		print (acc.check_balance())
	elif choice == "2":
		amount = float(input("Enter withdrawn amount : "))
		print (acc.cash_withdraw(amount))
		print (acc.check_balance())
	elif choice == "3":
		amount = float(input("Enter received amount : "))
		print (acc.cash_received(amount))
	elif choice == "4":
		print ("welcome")
		break
	else:
		print ("Invalide Option -- Retry ")


	print ("\n############## Choice Option #################")
	print ("1. Cash Balance")
	print ("2. Cash Withdraw")
	print ("3. Cash Received")
	print ("4. Exit")
