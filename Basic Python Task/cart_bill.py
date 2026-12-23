bill = int(input("Enter the bill amount : "))

def cart_disc(x):
	delv_fee = 60

	if x >= 1000:
		discount = ((x * 0.1) + delv_fee)
		return (discount)
	else:
		discount = 0
		return (discount)

final_bill = bill - cart_disc(bill)
discount = cart_disc(bill)

print (f"The Bill amount = {bill} \nThe Discount amount = {discount} \nThe final amount = {final_bill}")
