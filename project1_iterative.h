#ifndef PROJECT1_ITERATIVE_H
#define PROJECT1_ITERATIVE_H


// C++ includes
#include<vector>
#include<string>
#include<fstream>
#include<cmath>
#include<cassert>
#include<sstream>
#include<chrono>
#include "dense_linear_algebra.h"
#include <iostream>

//===================================================
/// Namespace for basic dense linear algebra 
/// (continuation from dense_linear_algebra.h)
//===================================================
namespace BasicDenseLinearAlgebra
{



  //===================================================
  /// Class for a solver of a linear system Ax=b
  //===================================================
  class LinearSolver
  {

  public:

    /// Constructor
    LinearSolver() {}

    /// Destructor
    ~LinearSolver() {}

    /// Solve linear system (pure virtual)
    virtual DoubleVector solve(const SquareDoubleMatrix& A,
                               const DoubleVector& b) =0;

  protected:

    // NOTE: LU decomposition here as we require it to test if
    // matrix is singular

    /// Perform the LU decomposition of the matrix
    void factorise(const SquareDoubleMatrix& matrix);

    /// Storage for the index of permutations in the LU solve
    /// (used to handle pivoting)
    std::vector<unsigned> Index;
  
    /// Storage for the LU decomposition (flat-packed into nxn vector)
    std::vector<double> LU_factors;
 };


  //===================================================
  /// Class for the method of solving a linear system
  /// by LU Decomposition with partial pivoting
  //===================================================
  class LUSolver : public LinearSolver
  {

  public:

    /// Constructor
    LUSolver() {}

    /// Destructor
    ~LUSolver() {}

    /// Do the linear solve: Takes matrix and rhs
    /// vector and returns the solution of the linear system
    virtual DoubleVector solve(const SquareDoubleMatrix&  matrix,
                      const DoubleVector& rhs)
    {
      // Factorise
      factorise(matrix);
      
      // Get result via backsubstitution
      DoubleVector result=backsub(rhs);

      return result;
    }

  private:
  
    /// Do the backsubstitution step to solve the system LU result = rhs
    DoubleVector backsub(const DoubleVector& rhs);
  
  };



  //===================================================
  /// Class for an iterative solver of a linear
  /// system Ax=b
  //===================================================
  class IterativeLinearSolver : public LinearSolver
  {

  public:

    /// Constructor
    IterativeLinearSolver() {}

    /// Destructor
    ~IterativeLinearSolver() {}

    /// Gets the allowed tolerance between the exact answer
    /// and the calculated approximation
    double& tol()
    {
      return tolerance;
    }

    /// Gets the maximum allowed number of iterations before 
    /// giving up on convergence
    unsigned& max_iter()
    {
      return max_iterations;
    }

  protected:

    // NOTE: variables are 'protected' as they are required in
    // the JacobiSolver class which is derived from this class

    /// Maximum number of iterations
    unsigned max_iterations=100;

    /// Allowed tolerance
    double tolerance=1.0e-10;
  };



  //===================================================
  /// Error for iterative linear solvers
  //===================================================
  class IterativeSolverOutOfIterationsError : public LinearSolverError
  {

  public:

    /// Error message when max_iterations is reached
    IterativeSolverOutOfIterationsError() :
      LinearSolverError("Iterative solver has reached the maximum number of iterations")
    {}

  };


  //===================================================
  /// Class for the method of solving a linear system
  /// by Jacobi iteration
  //===================================================
  class JacobiSolver : public IterativeLinearSolver
  {

  public:

    /// Constructor
    JacobiSolver() {}

    /// Destructor
    ~JacobiSolver() {}

    /// Do the linear solve: Takes matrix and rhs
    /// vector and returns the solution of the linear system.
    virtual DoubleVector solve(const SquareDoubleMatrix& matrix,
                               const DoubleVector& rhs)
    {
      // Check matrix is non-singular (can be commented out if
      // allowed to assume matrix is non-singular)
      factorise(matrix);
      
      /// Set the number of unknowns
      const unsigned n = matrix.n();

      /// Stores whether the iteration has converged or not
      bool converged = false;

      /// Inverse of the diagonal of the given matrix
      SquareDoubleMatrix inverse_diagonal(n);

      /// Given matrix with diagonal elements set to 0
      SquareDoubleMatrix upper_plus_lower(n);

      // Loop allows us to look at every element in the matrix
      // being solved. Used to set up inverse_diagonal and
      // upper_plus_lower matrices
      for (unsigned i=0;i<n;i++)
      {
        for (unsigned j=0;j<n;j++)
        {
          if (i==j)
          {

            // Check diagonal element is non-zero
            if (matrix(i,j)==0.0)
            {
              std::string error_message=
              "Division by zero detected.";
              throw LinearSolverError(error_message.c_str());
            }

            // If we are at a diagonal element in the matrix, 
            // store its inverse in this position in the inverse
            // diagonal matrix
            inverse_diagonal(i,j)=1/matrix(i,j);

            // Set any diagonal element in the upper plus lower
            // matrix to be 0
            upper_plus_lower(i,j)=0.0;
          }
          else
          {
            // If not at a diagonal element, set the value in
            // upper plus lower matrix to be the value in 
            // the given matrix
            upper_plus_lower(i,j)=matrix(i,j);

            // Set any elements not on the diagonal to 0
            // in the inverse diagonal matrix
            inverse_diagonal(i,j)=0.0;
          }
        }
      }

      /// Number of iterations that have been performed to
      /// obtain solution
      unsigned iterations=0;

      /// Variable to help us in our calculations
      double sum=0.0;

      /// Stores the approximation being calculated (k+1-th)
      DoubleVector current_approximation(n);

      /// Used to temporarily store the current approximation
      DoubleVector temp_approximation(n);

      /// Stores the previous approximation (k-th)
      DoubleVector previous_approximation(n);

      // Loop performs the Jacobi iteration until either the
      // maximum number of iterations is reached, or the iteration
      // converges
      for (unsigned iter=0;iter<max_iterations;iter++)
      {

        // The previous k+1-th approximation becomes the k-th approximation
        previous_approximation=current_approximation;

        // Calculate the vector b-(L+U)x
        for (unsigned i=0;i<n;i++)
        {
          for (unsigned j=0;j<n;j++)
          {
            sum += upper_plus_lower(i,j)*current_approximation[j];
          }
          temp_approximation[i]=rhs[i]-sum;
          sum=0.0;
        }

        // Multiply by inverse diagonal to end the calculation
        for (unsigned i=0;i<n;i++)
        {
          for (unsigned j=0;j<n;j++)
          {
            sum += inverse_diagonal(i,j)*temp_approximation[j];
          }
          current_approximation[i]=sum;
          sum=0.0;
        }

        /// Used to store differences between x_is and x_(i+1)s
        /// (in approximation vector)
        double difference=0.0;

        /// Stores maximum difference found between an x_i and x_(i+1)
        double max_difference=0.0;

        // Find max|x_i^[n+1]-x_i^[n]|
        for (unsigned i=0;i<n;i++)
        {
          difference=fabs(current_approximation[i]-previous_approximation[i]);
          if (difference > max_difference)
          {
            max_difference=difference;
          }
        }

        // If our approximation is accurate enough to be satisfactory,
        // end the loop
        if (max_difference < tolerance)
        {
          converged = true;
          iterations=iter+1;
          break;
        }
      }

      // If we still have that the iteration has not converged
      // (i.e. for loop reached max_iterations) throw an error.
      // Otherwise return the approximation
      if (converged==false)
      {
        throw IterativeSolverOutOfIterationsError();
      }
      else
      {
        return current_approximation;
      }
    }

  };


  //=============================================================================
  /// LU decompose the matrix.
  //=============================================================================
  void LinearSolver::factorise(const SquareDoubleMatrix& matrix)
  {
    // Set the number of unknowns
    const unsigned n = matrix.n();
    
    // Allocate storage for the LU factors and the permutation index
    // set entries to zero.
    LU_factors.resize(n*n,0.0);
    Index.resize(n,0);

    // Now we know that memory has been allocated, copy over
    // the matrix values
    unsigned count = 0;
    for (unsigned i = 0; i < n; i++)
    {
      for (unsigned j = 0; j < n; j++)
      {
        LU_factors[count] = matrix(i, j);
        ++count;
      }
    }

    // Loop over columns
    for (unsigned j = 0; j < n; j++)
    {
      // Initialise imax, the row with the largest entry in the present column
      unsigned imax = 0;

      // Do rows up to diagonal
      for (unsigned i = 0; i < j; i++)
      {
        double sum = LU_factors[n * i + j];
        for (unsigned k = 0; k < i; k++)
        {
          sum -= LU_factors[n * i + k] * LU_factors[n * k + j];
        }
        LU_factors[n * i + j] = sum;
      }
    
      // Initialise search for largest pivot element
      double largest_entry = 0.0;

      // Do rows below diagonal -- here we still have to pivot!
      for (unsigned i = j; i < n; i++)
      {
        double sum = LU_factors[n * i + j];
        for (unsigned k = 0; k < j; k++)
        {
          sum -= LU_factors[n * i + k] * LU_factors[n * k + j];
        }
        LU_factors[n * i + j] = sum;
        
        // New largest entry found in a row below the diagonal?
        double tmp = std::fabs(sum);
        if (tmp >= largest_entry)
        {
          largest_entry = tmp;
          imax = i;
        }
      }
    
      // Test to see if we need to interchange rows; if so, do it!
      if (j != imax)
      {
        for (unsigned k = 0; k < n; k++)
        {
          double tmp = LU_factors[n * imax + k];
          LU_factors[n * imax + k] = LU_factors[n * j + k];
          LU_factors[n * j + k] = tmp;
        }
            
      }
    
      // Record the index (renumbering rows of the orignal linear
      // system to reflect pivoting)
      Index[j] = imax;
    
      // Divide by pivot element
      if (j != n - 1)
      {
        double pivot= LU_factors[n * j + j];
        if (pivot==0.0)
        {
          std::string error_message=
          "Singular matrix: zero pivot in row "+std::to_string(j);
          throw LinearSolverError(error_message.c_str());
        }
        double tmp = 1.0 / pivot;
        for (unsigned i = j + 1; i < n; i++)
        {
          LU_factors[n * i + j] *= tmp;
        }
      }
    
    } // End of loop over columns


  }
 

//=============================================================================
/// Do the backsubstitution for the DenseLU solver.
//=============================================================================
 DoubleVector LUSolver::backsub(const DoubleVector& rhs)
 {
 
  // Initially copy the rhs vector into the result vector
  const unsigned n = rhs.n();
  DoubleVector result(n);
  for (unsigned i = 0; i < n; ++i)
   {
    result[i] = rhs[i];
   }
 
  // Loop over all rows for forward substitution
  unsigned k = 0;
  for (unsigned i = 0; i < n; i++)
   {
    unsigned ip = Index[i];
    double sum = result[ip];
    result[ip] = result[i];
    if (k != 0)
     {
      for (unsigned j = k - 1; j < i; j++)
       {
        sum -= LU_factors[n * i + j] * result[j];
       }
     }
    else if (sum != 0.0)
     {
      k = i + 1;
     }
    result[i] = sum;
   }
 
  // Now do the back substitution
  // Note: this has to be an int to avoid wrapping around!
  for (int i = n - 1; i >= 0; i--)
   {
    double sum = result[i];
    for (unsigned j = i + 1; j < n; j++)
     {
      sum -= LU_factors[n * i + j] * result[j];
     }
    result[i] = sum / LU_factors[n * i + i];
   }

  return result;
 }
 
} // end of namespace
  
  
#endif
