def explain_prediction(power, delay, area, circuit, category):

    power = float(power)
    delay = float(delay)
    area = float(area)

    report = f"""
================================================
       MACHINE LEARNING PPA ANALYSIS REPORT
================================================

CIRCUIT INFORMATION
-------------------
Category: {category}
Circuit: {circuit}

1. POWER ANALYSIS
-----------------
Predicted Power: {power:.4f} mW

Power represents the estimated electrical
power consumed by the selected circuit.

2. PERFORMANCE ANALYSIS
-----------------------
Predicted Delay: {delay:.4f} ns

Delay represents the estimated signal
propagation time through the circuit.

3. AREA ANALYSIS
----------------
Predicted Area: {area:.4f} um2

Area represents the estimated silicon
area required for circuit implementation.

4. PPA SUMMARY
--------------
Power: {power:.4f} mW
Delay: {delay:.4f} ns
Area: {area:.4f} um2

Power indicates energy consumption.
Delay indicates timing performance.
Area indicates hardware utilization.

5. DESIGN OPTIMIZATION SUGGESTIONS
----------------------------------
- Apply low-power design techniques.
- Optimize critical timing paths.
- Reduce unnecessary logic operations.
- Consider efficient circuit architectures.
- Balance power, performance and area.

6. CONCLUSION
-------------
The trained Machine Learning models estimated
the PPA parameters for the selected circuit.

The results are dataset-based predictions
and not direct hardware measurements.

================================================
"""

    return report