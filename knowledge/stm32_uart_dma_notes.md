# STM32F7 UART with DMA — Working Notes

Target: STM32F746G-DISCO (STM32F746NGH6), HAL library, USART1 on PA9 (TX) / PB7 (RX).

## Clock and GPIO setup

- Enable clocks: `__HAL_RCC_USART1_CLK_ENABLE()`, `__HAL_RCC_DMA2_CLK_ENABLE()`,
  `__HAL_RCC_GPIOA_CLK_ENABLE()`, `__HAL_RCC_GPIOB_CLK_ENABLE()`.
- PA9 and PB7 must be configured as alternate function `GPIO_AF7_USART1`,
  `GPIO_MODE_AF_PP`, `GPIO_PULLUP`, `GPIO_SPEED_FREQ_VERY_HIGH`.

## DMA mapping (STM32F7, DMA2)

| Peripheral  | Stream       | Channel |
|-------------|--------------|---------|
| USART1_TX   | DMA2_Stream7 | CH4     |
| USART1_RX   | DMA2_Stream2 | CH4     |

Registers involved: `DMA_SxCR` (stream config), `DMA_SxNDTR` (data count),
`DMA_SxPAR` (peripheral address = `&USART1->TDR`), `DMA_SxM0AR` (memory address).

## Init order that actually works

1. `HAL_UART_MspInit()` — clocks, GPIO AF, DMA stream init, link handles with
   `__HAL_LINKDMA(huart, hdmatx, hdma_usart1_tx)`.
2. Set NVIC priority for `DMA2_Stream7_IRQn` and `USART1_IRQn`, then enable both.
3. `HAL_UART_Init()` with 115200 baud, 8N1, `UART_HWCONTROL_NONE`.
4. Start transfers with `HAL_UART_Transmit_DMA()` / `HAL_UART_Receive_DMA()`.

## Common failure causes

- **DMA transfer never completes**: NVIC interrupt for the DMA stream not enabled,
  so `HAL_DMA_IRQHandler` never runs and the UART handle stays in `HAL_UART_STATE_BUSY_TX`.
- **First byte corrupted**: TE bit set before GPIO AF configured; always do MspInit first.
- **Overrun error (ORE)**: RX DMA not restarted after a completed transfer in
  normal (non-circular) mode. Use `DMA_CIRCULAR` for continuous reception.
- **Data visible only after reset**: DCache enabled on F7 without cache maintenance.
  Call `SCB_CleanDCache_by_Addr()` before TX DMA and `SCB_InvalidateDCache_by_Addr()`
  after RX DMA, or place buffers in DTCM RAM (0x20000000) which is not cached.
