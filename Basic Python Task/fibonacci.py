x = int(input("Enter a number : "))

def fibonacci (x):
	if x <=1:
		return x
	else:
		y = int(fibonacci (x-1) + fibonacci (x-2))
	#	print (x)
		return y

print (fibonacci(x))
