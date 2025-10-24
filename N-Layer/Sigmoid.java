/**
* Sigmoid activation function, defined by 1 / (1 + e^-x)
* 
* @author Victor Gong
* @version 4/26/2024
*
* Table of Contents:
* f
* fPrime
*/

public class Sigmoid implements ActivationFunction
{
   public double f(double x)
   {
      return 1.0 / (1.0 + Math.exp(-x));
   }

   public double fPrime(double x)
   {
      double activationResult = f(x);
      return activationResult * (1.0 - activationResult);
   }
} //public class Sigmoid implements ActivationFunction

