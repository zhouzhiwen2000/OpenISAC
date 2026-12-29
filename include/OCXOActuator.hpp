#ifndef OPENISAC_OCXO_ACTUATOR_HPP
#define OPENISAC_OCXO_ACTUATOR_HPP

/** @brief Frequency-only hardware boundary for OCXODiscipliner. Positive commands
 * raise the local oscillator frequency. Backend-specific DAC words stay private.
 */
class OCXOActuator {
public:
    virtual ~OCXOActuator() = default;
    /** @brief Commanded offset relative to the backend's initial reference. */
    virtual double current_offset_ppm() const = 0;
    /** @brief Return the accepted (quantized and limited) change in ppm. */
    virtual double apply_delta_ppm(double desired_delta_ppm) = 0;
};

#endif
