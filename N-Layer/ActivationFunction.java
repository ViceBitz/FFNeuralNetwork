/**
* Generic interface for activation function, allowing for the creation of various different activation functions
* 
* @author Victor Gong
* @version 4/26/2024
*
* Table of Contents:
* f
* fPrime
*/

public interface ActivationFunction
{
   double f(double x);
   double fPrime(double x);
}