z =  int(input ("Enter the NUMBER : "))

#n = z+1

print (type(z))

def isPrime(z):
	if z <= 1:
		return ("Not PRIME number")
	else:
		#n = z+1
		for i in range (2, z):
			if z % i == 0:
				return ("not PRIME number")
				break
		return ("PRIME number")

print (isPrime(z))
