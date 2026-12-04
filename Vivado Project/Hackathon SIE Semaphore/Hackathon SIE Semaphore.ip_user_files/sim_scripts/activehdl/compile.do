transcript off
onbreak {quit -force}
onerror {quit -force}
transcript on

vlib work
vlib activehdl/xpm
vlib activehdl/xil_defaultlib

vmap xpm activehdl/xpm
vmap xil_defaultlib activehdl/xil_defaultlib

vlog -work xpm   -sv2k12 "+incdir+../../../../../../../../../../AMDDesignTools/2026.2/Vivado/data/rsb/busdef" "+incdir+../../../Hackathon SIE Semaphore.gen/sources_1/ip/clk_wiz_0" -l xpm -l xil_defaultlib \
"C:/AMDDesignTools/2026.2/Vivado/data/ip/xpm/xpm_cdc/hdl/xpm_cdc.sv" \

vcom -work xpm  -93  \
"C:/AMDDesignTools/2026.2/Vivado/data/ip/xpm/xpm_VCOMP.vhd" \

vlog -work xil_defaultlib   -v2k5 "+incdir+../../../../../../../../../../AMDDesignTools/2026.2/Vivado/data/rsb/busdef" "+incdir+../../../Hackathon SIE Semaphore.gen/sources_1/ip/clk_wiz_0" -l xpm -l xil_defaultlib \
"../../../Hackathon SIE Semaphore.gen/sources_1/ip/clk_wiz_0/clk_wiz_0_clk_wiz.v" \
"../../../Hackathon SIE Semaphore.gen/sources_1/ip/clk_wiz_0/clk_wiz_0.v" \
"../../../Hackathon SIE Semaphore.srcs/sources_1/new/VGA_SYNC.v" \

vlog -work xil_defaultlib   -sv2k12 "+incdir+../../../../../../../../../../AMDDesignTools/2026.2/Vivado/data/rsb/busdef" "+incdir+../../../Hackathon SIE Semaphore.gen/sources_1/ip/clk_wiz_0" -l xpm -l xil_defaultlib \
"../../../Hackathon SIE Semaphore.srcs/sources_1/new/main.v" \

vlog -work xil_defaultlib \
"glbl.v"

